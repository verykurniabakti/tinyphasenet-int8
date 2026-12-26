#ifdef MODEL_XIAONET

// XiaoNet (Xiao et al., PNAS Nexus 2026) on the ESP32-S3: latency, power and energy per window, port check against
// the Python scores, and detection counts on the same 100 STEAD test windows as the other models.
// Build flags: -DMODEL_XIAONET, plus -DXIAONET_FP32 for the Float32 model (INT8 otherwise) and -DARENA_INTERNAL to put
// the tensor arena in internal SRAM (PSRAM otherwise). The power sensor is an INA226 (ina226_min.h).
// The upsampling is exported as RESIZE_NEAREST_NEIGHBOR because the SPLIT + CONCATENATION form has up to 3072 inputs
// and the TFLite Micro concatenation kernel accepts at most 10.

#include <math.h>
#include <algorithm>
#include <vector>
#include <Wire.h>
#include "ina226_min.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_timer.h"
#include "esp_heap_caps.h"
#include "soc/rtc_cntl_reg.h"

#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#ifdef XIAONET_FP32
#include "xiaonet_fp32_model.h"
#include "hw_eval_xiaonet_fp32.h"
#define QOUT_NAME "float32"
#define VARIANT_NAME "Float32"
#else
#include "xiaonet_int8_model.h"
#include "hw_eval_xiaonet_int8.h"
#define QOUT_NAME "int8"
#define VARIANT_NAME "INT8 penuh"
#endif

static Ina226Min ina;
static bool g_has_ina = false;

static uint8_t* tensor_arena = nullptr;
static size_t tensor_arena_size = 0;
static const char* arena_location = "Unknown";

static const tflite::Model* tflite_model = nullptr;
static tflite::MicroInterpreter* interpreter = nullptr;
static TfLiteTensor* model_input = nullptr;
static TfLiteTensor* model_output = nullptr;

constexpr int WARMUP_REPS = 5;
constexpr int MEASURE_REPS = XN_N;   // exactly 100 test windows (50 earthquake + 50 noise)
constexpr int IDLE_MS = 2000;

static float invoke_ms[MEASURE_REPS];

enum Phase : int { PHASE_NONE = 0, PHASE_IDLE = 1, PHASE_ACTIVE = 2 };
static volatile int g_phase = PHASE_NONE;
static volatile bool g_sampler_run = true;
static volatile double g_sum_mW[3] = {0, 0, 0};
static volatile uint32_t g_n[3] = {0, 0, 0};

void powerSamplerTask(void*) {
  while (g_sampler_run) {
    int before = g_phase;
    float p = ina.getPower_mW();
    int after = g_phase;
    if (p >= 0.0f && before == after && before != PHASE_NONE) {
      g_sum_mW[before] += p;
      g_n[before]++;
    }
    vTaskDelay(1);
  }
  vTaskDelete(NULL);
}

void computeStats(const float* d, int n, float* mean, float* sd, float* mn, float* mx, float* med) {
  double s = 0, s2 = 0;
  *mn = d[0]; *mx = d[0];
  std::vector<float> sorted(d, d + n);
  std::sort(sorted.begin(), sorted.end());
  *med = (n % 2 == 0) ? (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0f : sorted[n / 2];
  for (int i = 0; i < n; i++) {
    s += d[i];
    s2 += (double)d[i] * d[i];
    if (d[i] < *mn) *mn = d[i];
    if (d[i] > *mx) *mx = d[i];
  }
  double m = s / n;
  double v = s2 / n - m * m;
  *mean = (float)m;
  *sd = (float)(v > 0 ? sqrt(v) : 0.0);
}

// Maximum probability over the 3072 time steps. Output shape: [1, 3072, 1] (sigmoid).
float maxScore() {
  const int steps = model_output->dims->data[1];
  const int channels = model_output->dims->data[2];
#ifdef XIAONET_FP32
  const float* o = model_output->data.f;
  float best = -1e30f;
  for (int t = 0; t < steps; t++) if (o[t * channels] > best) best = o[t * channels];
  return best;
#else
  const int8_t* o = model_output->data.int8;
  int8_t best = -128;
  for (int t = 0; t < steps; t++) if (o[t * channels] > best) best = o[t * channels];
  return (best - model_output->params.zero_point) * model_output->params.scale;
#endif
}

void profilingTask(void*) {
  Serial.println("[TASK] Starting the profiling sequence for XiaoNet...");

  if (g_has_ina) {
    g_phase = PHASE_IDLE;
    vTaskDelay(pdMS_TO_TICKS(IDLE_MS));
    g_phase = PHASE_NONE;
  }

  uint32_t tp = 0, tn = 0, fp = 0, fn = 0;
  float max_abs_diff = 0.0f;
  int mismatched_decisions = 0;

  Serial.println("[INFO] Running warm-up and measurement iterations...");
  for (int r = -WARMUP_REPS; r < MEASURE_REPS; r++) {
    const int w = (r + WARMUP_REPS) % XN_N;

#ifdef XIAONET_FP32
    float* in = model_input->data.f;
    for (int i = 0; i < XN_WINDOW * XN_CH; i++) in[i] = (float)XN_INPUTS[w][i] * XN_SCALE;
#else
    memcpy(model_input->data.raw, XN_INPUTS[w], sizeof(XN_INPUTS[w]));
#endif

    if (r >= 0 && g_has_ina) g_phase = PHASE_ACTIVE;
    int64_t t0 = esp_timer_get_time();
    TfLiteStatus st = interpreter->Invoke();
    int64_t t1 = esp_timer_get_time();
    if (r >= 0 && g_has_ina) g_phase = PHASE_NONE;

    if (st != kTfLiteOk) {
      Serial.println("[ERROR] interpreter->Invoke() failed!");
      break;
    }

    float elapsed_ms = (t1 - t0) / 1000.0f;
    float score = maxScore();

    if (r >= 0) {
      invoke_ms[r] = elapsed_ms;
      const bool pred = score >= XN_THR;
      const bool label = XN_LABELS[w] == 1;
      if (pred && label) tp++;
      else if (!pred && !label) tn++;
      else if (pred && !label) fp++;
      else fn++;

      float diff = fabsf(score - XN_PY[w]);
      if (diff > max_abs_diff) max_abs_diff = diff;
      if (pred != (XN_PY[w] >= XN_THR)) mismatched_decisions++;

      if ((r + 1) % 10 == 0 || r == 0) {
        Serial.printf("[PROG] Repetition %2d/%2d: latency = %7.2f ms | score = %.5f (Py = %.5f, difference = %.6f)\n",
                      r + 1, MEASURE_REPS, elapsed_ms, score, XN_PY[w], diff);
      }
    } else {
      Serial.printf("[WARM] Warmup %d: latency = %7.2f ms | score = %.5f (Py = %.5f)\n",
                    r + WARMUP_REPS + 1, elapsed_ms, score, XN_PY[w]);
    }
    vTaskDelay(pdMS_TO_TICKS(10));
  }

  g_sampler_run = false;

  float im, isd, imn, imx, imed;
  computeStats(invoke_ms, MEASURE_REPS, &im, &isd, &imn, &imx, &imed);

  const double idle_mW = (g_has_ina && g_n[PHASE_IDLE]) ? g_sum_mW[PHASE_IDLE] / g_n[PHASE_IDLE] : 0.0;
  const double active_mW = (g_has_ina && g_n[PHASE_ACTIVE]) ? g_sum_mW[PHASE_ACTIVE] / g_n[PHASE_ACTIVE] : 0.0;

  Serial.println("\n=======================================================");
  Serial.printf(" MEASUREMENT RESULTS, XIAONET (" VARIANT_NAME ")\n");
  Serial.printf(" Model                          | XiaoNet (seed 42, 20,208 parameters)\n");
  Serial.printf(" Input Tensor                   | [1, %d, %d] (" QOUT_NAME ")\n", XN_WINDOW, XN_CH);
  Serial.printf(" Output Tensor                  | [1, %d, 1] (" QOUT_NAME ")\n", XN_WINDOW);
  Serial.println("-------------------------------------------------------");
  Serial.printf(" CPU Frequency                  | %d MHz\n", getCpuFrequencyMhz());
  Serial.printf(" Model size (flash)             | %u bytes (%.2f KB)\n", g_model_xiaonet_len, g_model_xiaonet_len / 1024.0);
  Serial.printf(" Tensor arena location          | %s\n", arena_location);
  Serial.printf(" Tensor arena used              | %.2f KB (of %.2f KB allocated)\n",
                interpreter->arena_used_bytes() / 1024.0, tensor_arena_size / 1024.0);
  Serial.println("-------------------------------------------------------");
  Serial.printf(" Invoke latency (Mean +- Std)   | %.2f +- %.2f ms\n", im, isd);
  Serial.printf(" Invoke latency (Median)        | %.2f ms\n", imed);
  Serial.printf(" Invoke latency (Min - Max)     | %.2f - %.2f ms\n", imn, imx);
  if (g_has_ina) {
    Serial.printf(" Idle power                     | %.2f mW\n", idle_mW);
    Serial.printf(" Active power (during Invoke)   | %.2f mW\n", active_mW);
    Serial.printf(" Energy per inference           | %.2f mJ\n", active_mW * im / 1000.0);
    Serial.printf(" Net energy above idle          | %.2f mJ\n", (active_mW - idle_mW) * im / 1000.0);
    Serial.printf(" Power samples (idle / active)  | %u / %u (failed reads: %u)\n", g_n[PHASE_IDLE], g_n[PHASE_ACTIVE], ina.failures());
  } else {
    Serial.printf(" Power and energy               | [INA226 not connected]\n");
  }
  Serial.println("-------------------------------------------------------");
  Serial.printf(" PORT VALIDATION vs TFLITE PYTHON (N = %d windows):\n", XN_N);
  Serial.printf("   Maximum score difference     | %.6f\n", max_abs_diff);
  Serial.printf("   Decision agreement           | %d / %d (%.1f%%)\n",
                MEASURE_REPS - mismatched_decisions, MEASURE_REPS,
                100.0f * (MEASURE_REPS - mismatched_decisions) / (float)MEASURE_REPS);
  float prec = (tp + fp > 0) ? (float)tp / (tp + fp) : 0;
  float rec = (tp + fn > 0) ? (float)tp / (tp + fn) : 0;
  float f1 = (prec + rec > 0) ? 2 * prec * rec / (prec + rec) : 0;
  Serial.printf(" DETECTION ACCURACY (%d STEAD windows, threshold %.4f):\n", XN_N, XN_THR);
  Serial.printf("   TP: %u | TN: %u | FP: %u | FN: %u\n", tp, tn, fp, fn);
  Serial.printf("   Precision: %.4f | Recall: %.4f | F1-Score: %.4f\n", prec, rec, f1);
  Serial.println("=======================================================");
  Serial.println("[INFO] Benchmark done. System ready.");
  vTaskDelete(NULL);
}

void setup() {
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0);
  Serial.begin(115200);
  unsigned long t = millis();
  while (!Serial && millis() - t < 3000) delay(10);

  Serial.println("\n\n=======================================================");
  Serial.println("   BENCHMARK XIAONET ON ESP32-S3");
  Serial.println("=======================================================");

  Wire.begin(17, 18);
  Wire.setClock(400000);
  if (ina.begin()) {
    g_has_ina = true;
    Serial.println("[INFO] Sensor INA226 detected on I2C (17/18). Power telemetry ON.");
  } else {
    g_has_ina = false;
    Serial.println("[INFO] INA226 not detected. Continuing with the latency-only benchmark.");
  }

  tflite_model = tflite::GetModel(g_model_xiaonet);
  if (tflite_model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("[ERROR] TFLite model schema version mismatch!");
    while (1) delay(100);
  }
  Serial.println("[INFO] TFLite schema is valid.");

  static tflite::MicroMutableOpResolver<7> resolver;
  resolver.AddConv2D();
  resolver.AddDepthwiseConv2D();
  resolver.AddHardSwish();
  resolver.AddAdd();
  resolver.AddReshape();
  resolver.AddResizeNearestNeighbor();
  resolver.AddLogistic();

  size_t free_internal = heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  size_t free_spiram = heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  Serial.printf("[MEM] Largest internal SRAM block : %u bytes (%.2f KB)\n", free_internal, free_internal / 1024.0);
  Serial.printf("[MEM] Largest SPIRAM (PSRAM) block: %u bytes (%.2f KB)\n", free_spiram, free_spiram / 1024.0);

#ifdef ARENA_INTERNAL
  constexpr bool kForceInternal = true;
#else
  constexpr bool kForceInternal = false;
#endif
  if (free_spiram > 500 * 1024 && !kForceInternal) {
    tensor_arena_size = 1024 * 1024;
    tensor_arena = (uint8_t*)heap_caps_aligned_alloc(16, tensor_arena_size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    arena_location = "SPIRAM (PSRAM 8MB, Octal-SPI @ 80MHz)";
    Serial.println("[MEM] Allocating a 1024 KB tensor arena in SPIRAM (PSRAM).");
  } else {
    constexpr size_t kHeapReserve = 32 * 1024;
    tensor_arena_size = (free_internal > kHeapReserve) ? (free_internal - kHeapReserve) & ~(size_t)15 : 0;
    tensor_arena = (uint8_t*)heap_caps_aligned_alloc(16, tensor_arena_size, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    arena_location = "Internal SRAM";
    Serial.printf("[MEM] Allocating a %.2f KB tensor arena in internal SRAM.\n", tensor_arena_size / 1024.0);
  }
  if (tensor_arena == nullptr) {
    Serial.println("[ERROR] Tensor arena allocation failed!");
    while (1) delay(100);
  }

  static tflite::MicroInterpreter static_interpreter(tflite_model, resolver, tensor_arena, tensor_arena_size);
  interpreter = &static_interpreter;

  Serial.println("[INFO] Calling interpreter->AllocateTensors()...");
  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("[ERROR] AllocateTensors() FAILED. Check the arena size and the registered operators.");
    while (1) delay(100);
  }
  Serial.printf("[MEM] AllocateTensors() OK. Tensor arena in use: %u bytes (%.2f KB)\n",
                (unsigned)interpreter->arena_used_bytes(), interpreter->arena_used_bytes() / 1024.0);

  model_input = interpreter->input(0);
  model_output = interpreter->output(0);
  Serial.printf("[TENSOR] Input: shape [%d, %d, %d], type %d, scale %f, zp %d\n",
                model_input->dims->data[0], model_input->dims->data[1], model_input->dims->data[2],
                model_input->type, model_input->params.scale, model_input->params.zero_point);
  Serial.printf("[TENSOR] Output: shape [%d, %d, %d], type %d, scale %f, zp %d\n",
                model_output->dims->data[0], model_output->dims->data[1], model_output->dims->data[2],
                model_output->type, model_output->params.scale, model_output->params.zero_point);

  if (g_has_ina) {
    xTaskCreatePinnedToCore(powerSamplerTask, "PowerSampler", 4096, NULL, 2, NULL, 0);
  }
  xTaskCreatePinnedToCore(profilingTask, "ProfilingXiaoNet", 16384, NULL, 1, NULL, 1);
}

void loop() {
  vTaskDelay(pdMS_TO_TICKS(1000));
}

extern "C" void app_main(void) {
  initArduino();
  setup();
  while (true) loop();
}

#endif // MODEL_XIAONET
