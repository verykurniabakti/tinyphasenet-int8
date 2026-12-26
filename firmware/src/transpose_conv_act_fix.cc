// COPY of the TRANSPOSE_CONV kernel of espressif__esp-tflite-micro with ONE fix:
// CalculateOpData calls PopulateConvolutionQuantizationParams with kTfLiteActNone
// (hardcoded), so a ReLU fused into TRANSPOSE_CONV is ignored in the quantized model.
// In INT8 the effect is hidden by the output zero point (the range starts at 0), but in
// 16x8 (zero point 0, symmetric) negative values pass through and the model output becomes wrong.
// Fix: use params->activation. Registered through
// resolver.AddTransposeConv(tflite::Register_TRANSPOSE_CONV_ACT_FIX()).
// Found through debug/make_stage_models.py + env debug16 (8 Oct 2026).
/* Copyright 2024 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensorflow/lite/kernels/internal/reference/transpose_conv.h"

#include <cstddef>
#include <cstdint>

#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/transpose_conv.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/kernels/padding.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/transpose_conv.h"
#include "tensorflow/lite/micro/micro_log.h"

namespace tflite {
namespace {

struct OpData {
  ConvParams params;

  // A scratch buffer is required for quantized implementations.
  int scratch_buffer_index;

#ifdef USE_TFLM_COMPRESSION

  // scratch buffers for compressed tensors
  int filter_scratch_index;
  int bias_scratch_index;

#endif  // USE_TFLM_COMPRESSION

  // Index to the converted 64-bit bias buffer from 16-bit bias. This is
  // required to handle 16x8 transpose convolutions where a 16-bit bias is
  // provided, whereas the kernel expects 64-bit biases.
  int bias_converted_buffer_index;

  // Fast path (1-D shape, no scratch): see TransposeConvFast.
  bool fast;

  // Multiplier and shift arrays are required for the int8 implementation.
  int32_t* per_channel_output_multiplier;
  int32_t* per_channel_output_shift;
};

inline PaddingType RuntimePaddingType(TfLitePadding padding) {
  switch (padding) {
    case TfLitePadding::kTfLitePaddingSame:
      return PaddingType::kSame;
    case TfLitePadding::kTfLitePaddingValid:
      return PaddingType::kValid;
    case TfLitePadding::kTfLitePaddingUnknown:
    default:
      return PaddingType::kNone;
  }
}

TfLiteStatus CalculateOpData(TfLiteContext* context, TfLiteNode* node,
                             const TfLiteTransposeConvParams* params, int width,
                             int height, int filter_width, int filter_height,
                             const TfLiteType data_type, OpData* data) {
  bool has_bias = node->inputs->size == 4;
  // Check number of inputs/outputs
  TF_LITE_ENSURE(context, has_bias || node->inputs->size == 3);
  TF_LITE_ENSURE_EQ(context, node->outputs->size, 1);

  // Matching GetWindowedOutputSize in TensorFlow.
  auto padding = params->padding;
  int unused_output_width;
  int unused_output_height;
  TfLitePaddingValues padding_values = ComputePaddingHeightWidth(
      params->stride_height, params->stride_width, 1,
      1,  // Dilation height and width are always 1 for transpose_conv.
      height, width, filter_height, filter_width, padding,
      &unused_output_height, &unused_output_width);

  data->params.padding_type = RuntimePaddingType(padding);
  data->params.padding_values.width = padding_values.width;
  data->params.padding_values.height = padding_values.height;

  // Note that quantized inference requires that all tensors have their
  // parameters set. This is usually done during quantized training.
  if (data_type != kTfLiteFloat32) {
    MicroContext* micro_context = GetMicroContext(context);

    TfLiteTensor* input =
        micro_context->AllocateTempInputTensor(node, kTransposeConvInputTensor);
    TF_LITE_ENSURE(context, input != nullptr);
    TfLiteTensor* filter = micro_context->AllocateTempInputTensor(
        node, kTransposeConvFilterTensor);
    TF_LITE_ENSURE(context, filter != nullptr);
    TfLiteTensor* bias =
        micro_context->AllocateTempInputTensor(node, kTransposeConvBiasTensor);
    TfLiteTensor* output = micro_context->AllocateTempOutputTensor(
        node, kTransposeConvOutputTensor);
    TF_LITE_ENSURE(context, output != nullptr);
    int output_channels = filter->dims->data[kTransposeConvQuantizedDimension];

    TF_LITE_ENSURE_STATUS(tflite::PopulateConvolutionQuantizationParams(
        context, input, filter, bias, output, params->activation,
        &data->params.output_multiplier, &data->params.output_shift,
        &data->params.quantized_activation_min,
        &data->params.quantized_activation_max,
        data->per_channel_output_multiplier, data->per_channel_output_shift,
        output_channels));

    // TODO(b/192090531): Remove this once all 8x16 transpose conv models use
    // 64-bit biases.
    if (input->type == kTfLiteInt16) {
      TFLITE_DCHECK(filter->type == kTfLiteInt8);
      TFLITE_DCHECK(output->type == kTfLiteInt16);
      // Handle the case where the bias is 16 bits for 16x8 transpose
      // convolution where the kernel actually expects 64-bit biases.
      if (bias != nullptr && bias->type == kTfLiteInt16) {
        TFLITE_DCHECK(
            context->RequestScratchBufferInArena(
                context, GetTensorShape(bias).FlatSize() * sizeof(std::int64_t),
                &(data->bias_converted_buffer_index)) == kTfLiteOk);
      }
    }

    micro_context->DeallocateTempTfLiteTensor(input);
    micro_context->DeallocateTempTfLiteTensor(filter);
    micro_context->DeallocateTempTfLiteTensor(output);
    if (bias != nullptr) {
      micro_context->DeallocateTempTfLiteTensor(bias);
    }
  }
  return kTfLiteOk;
}


// ---------------------------------------------------------------------------------------------
// TRANSPOSE_CONV fast path for 1-D shapes (input, output and filter height = 1, height padding = 0).
// Replaces the reference "scatter" pattern (wide-stride filter access, Offset() on every MAC, int32/int64 scratch the size of the output)
// with a "gather" pattern: each output point sums the contributions of 1-2 input points, with the dot product over input channels
// (contiguous in both input and filter). The integer result is identical to the reference (exact integer sums, different order).
// ---------------------------------------------------------------------------------------------
template <typename TIn, typename TAcc>
void TransposeConvFast(const ConvParams& params, const int32_t* mult, const int32_t* shift, int in_w, int cin, const TIn* input,
                       int fw, int cout, const int8_t* filter, const TAcc* bias, int out_w, TIn* output, int32_t in_offset,
                       int32_t out_offset, bool add_offsets) {
  const int stride = params.stride_width, pad = params.padding_values.width;
  const int32_t amin = params.quantized_activation_min, amax = params.quantized_activation_max;
  for (int ox = 0; ox < out_w; ++ox) {
    // in_x valid: 0 <= ox + pad - in_x*stride < fw
    int lo = ox + pad - fw + 1; int ix0 = lo <= 0 ? 0 : (lo + stride - 1) / stride; int hi = ox + pad; int ix1 = hi < 0 ? -1 : hi / stride;
    if (ix1 > in_w - 1) ix1 = in_w - 1;
    for (int oc = 0; oc < cout; ++oc) {
      TAcc acc = 0;
      for (int ix = ix0; ix <= ix1; ++ix) {
        const int fx = ox + pad - ix * stride;
        const TIn* in = input + ix * cin;
        const int8_t* fl = filter + (oc * fw + fx) * cin;
        int32_t a = 0;   // 32-bit partial sum is safe: |product| <= 2^22 and cin <= 256 (checked in Prepare)
        if (add_offsets) { for (int ic = 0; ic < cin; ++ic) a += ((int32_t)in[ic] + in_offset) * (int32_t)fl[ic]; }
        else { for (int ic = 0; ic < cin; ++ic) a += (int32_t)in[ic] * (int32_t)fl[ic]; }
        acc += static_cast<TAcc>(a);
      }
      if (bias) acc += bias[oc];
      int32_t sc = MultiplyByQuantizedMultiplier(acc, mult[oc], shift[oc]);
      if (add_offsets) sc += out_offset;
      sc = std::max(sc, amin); sc = std::min(sc, amax);
      output[ox * cout + oc] = static_cast<TIn>(sc);
    }
  }
}

// Float32 version: the same gather pattern, without scratch. The order of summation per output point is the SAME as in reference_ops::TransposeConv float
// (ix ascending, then input channel ascending, summed sequentially into one accumulator, then bias, then activation clamp), so the result is bit-identical
// if the compiler treats multiply-add the same way. Verified on the board (output hash and score difference against Python).
void TransposeConvFastF32(const ConvParams& params, int in_w, int cin, const float* input, int fw, int cout, const float* filter, const float* bias, int out_w, float* output) {
  const int stride = params.stride_width, pad = params.padding_values.width;
  const float amin = params.float_activation_min, amax = params.float_activation_max;
  for (int ox = 0; ox < out_w; ++ox) {
    int lo = ox + pad - fw + 1; int ix0 = lo <= 0 ? 0 : (lo + stride - 1) / stride; int hi = ox + pad; int ix1 = hi < 0 ? -1 : hi / stride;
    if (ix1 > in_w - 1) ix1 = in_w - 1;
    for (int oc = 0; oc < cout; ++oc) {
      float acc = 0.0f;
      for (int ix = ix0; ix <= ix1; ++ix) {
        const int fx = ox + pad - ix * stride;
        const float* in = input + ix * cin;
        const float* fl = filter + (oc * fw + fx) * cin;
        for (int ic = 0; ic < cin; ++ic) acc += in[ic] * fl[ic];
      }
      if (bias) acc += bias[oc];
      acc = std::max(acc, amin); acc = std::min(acc, amax);
      output[ox * cout + oc] = acc;
    }
  }
}


// ---------------------------------------------------------------------------------------------
// Controlled variants of the TRANSPOSE_CONV kernel, to separate the sources of the speed-up of the replacement kernel.
// All variants give exactly the output of the reference kernel; they differ only in how the work is organised.
//   V0  reference kernel of the library (build with -DTCONV_REF)
//   V1  loop order of the reference (scatter), no Offset() calls (pointer arithmetic), accumulation in memory
//       (output tensor in Float32, scratch buffer when quantized), second pass for bias and activation
//   V2  loop order of the replacement (gather), accumulation in memory through a volatile accumulator (one load and
//       one store per multiply-accumulate), second pass for bias and activation
//   V3  replacement kernel: gather, accumulation in a register, one pass (the default)
// Select with -DTCONV_VARIANT=1, 2 or 3. Quantized V1 and V2 need the int32 (INT8) or int64 (16x8) scratch buffer of the
// reference kernel, which Prepare then requests. The functions are always compiled so that the host test can call each one.
// ---------------------------------------------------------------------------------------------
#ifndef TCONV_VARIANT
#define TCONV_VARIANT 3
#endif
#if TCONV_VARIANT < 1 || TCONV_VARIANT > 3
#error "TCONV_VARIANT must be 1, 2 or 3"
#endif

inline void TconvFinishF32(const ConvParams& params, const float* bias, int out_w, int cout, float* output) {
  const float amin = params.float_activation_min, amax = params.float_activation_max;
  for (int ox = 0; ox < out_w; ++ox) {
    for (int oc = 0; oc < cout; ++oc) {
      float acc = output[ox * cout + oc];
      if (bias) acc += bias[oc];
      acc = std::max(acc, amin); acc = std::min(acc, amax);
      output[ox * cout + oc] = acc;
    }
  }
}

template <typename TIn, typename TAcc>
inline void TconvFinishQ(const ConvParams& params, const int32_t* mult, const int32_t* shift, const TAcc* bias, const TAcc* scratch,
                         int out_w, int cout, TIn* output, int32_t out_offset, bool add_offsets) {
  const int32_t amin = params.quantized_activation_min, amax = params.quantized_activation_max;
  for (int ox = 0; ox < out_w; ++ox) {
    for (int oc = 0; oc < cout; ++oc) {
      TAcc acc = scratch[ox * cout + oc];
      if (bias) acc += bias[oc];
      int32_t sc = MultiplyByQuantizedMultiplier(acc, mult[oc], shift[oc]);
      if (add_offsets) sc += out_offset;
      sc = std::max(sc, amin); sc = std::min(sc, amax);
      output[ox * cout + oc] = static_cast<TIn>(sc);
    }
  }
}

// V1, Float32.
void TransposeConvV1F32(const ConvParams& params, int in_w, int cin, const float* input, int fw, int cout, const float* filter,
                        const float* bias, int out_w, float* output) {
  const int stride = params.stride_width, pad = params.padding_values.width;
  const int n = out_w * cout, fstep = fw * cin;
  for (int i = 0; i < n; ++i) output[i] = 0.0f;
  for (int ix = 0; ix < in_w; ++ix) {
    const int origin = ix * stride - pad;
    for (int ic = 0; ic < cin; ++ic) {
      const float iv = input[ix * cin + ic];
      for (int fx = 0; fx < fw; ++fx) {
        const int ox = origin + fx;
        if (ox < 0 || ox >= out_w) continue;
        const float* fp = filter + fx * cin + ic;
        float* op = output + ox * cout;
        for (int oc = 0; oc < cout; ++oc) op[oc] += iv * fp[oc * fstep];
      }
    }
  }
  TconvFinishF32(params, bias, out_w, cout, output);
}

// V2, Float32.
void TransposeConvV2F32(const ConvParams& params, int in_w, int cin, const float* input, int fw, int cout, const float* filter,
                        const float* bias, int out_w, float* output) {
  const int stride = params.stride_width, pad = params.padding_values.width;
  for (int ox = 0; ox < out_w; ++ox) {
    int lo = ox + pad - fw + 1; int ix0 = lo <= 0 ? 0 : (lo + stride - 1) / stride; int hi = ox + pad; int ix1 = hi < 0 ? -1 : hi / stride;
    if (ix1 > in_w - 1) ix1 = in_w - 1;
    for (int oc = 0; oc < cout; ++oc) {
      volatile float* o = output + ox * cout + oc;
      *o = 0.0f;
      for (int ix = ix0; ix <= ix1; ++ix) {
        const int fx = ox + pad - ix * stride;
        const float* in = input + ix * cin;
        const float* fl = filter + (oc * fw + fx) * cin;
        for (int ic = 0; ic < cin; ++ic) *o = *o + in[ic] * fl[ic];
      }
    }
  }
  TconvFinishF32(params, bias, out_w, cout, output);
}

// V1, quantized.
template <typename TIn, typename TAcc>
void TransposeConvV1(const ConvParams& params, const int32_t* mult, const int32_t* shift, int in_w, int cin, const TIn* input,
                     int fw, int cout, const int8_t* filter, const TAcc* bias, int out_w, TIn* output, int32_t in_offset,
                     int32_t out_offset, bool add_offsets, TAcc* scratch) {
  const int stride = params.stride_width, pad = params.padding_values.width;
  const int n = out_w * cout, fstep = fw * cin;
  for (int i = 0; i < n; ++i) scratch[i] = 0;
  for (int ix = 0; ix < in_w; ++ix) {
    const int origin = ix * stride - pad;
    for (int ic = 0; ic < cin; ++ic) {
      const int32_t iv = static_cast<int32_t>(input[ix * cin + ic]) + (add_offsets ? in_offset : 0);
      for (int fx = 0; fx < fw; ++fx) {
        const int ox = origin + fx;
        if (ox < 0 || ox >= out_w) continue;
        const int8_t* fp = filter + fx * cin + ic;
        TAcc* sp = scratch + ox * cout;
        for (int oc = 0; oc < cout; ++oc) sp[oc] += static_cast<TAcc>(iv * static_cast<int32_t>(fp[oc * fstep]));
      }
    }
  }
  TconvFinishQ<TIn, TAcc>(params, mult, shift, bias, scratch, out_w, cout, output, out_offset, add_offsets);
}

// V2, quantized.
template <typename TIn, typename TAcc>
void TransposeConvV2(const ConvParams& params, const int32_t* mult, const int32_t* shift, int in_w, int cin, const TIn* input,
                     int fw, int cout, const int8_t* filter, const TAcc* bias, int out_w, TIn* output, int32_t in_offset,
                     int32_t out_offset, bool add_offsets, TAcc* scratch) {
  const int stride = params.stride_width, pad = params.padding_values.width;
  for (int ox = 0; ox < out_w; ++ox) {
    int lo = ox + pad - fw + 1; int ix0 = lo <= 0 ? 0 : (lo + stride - 1) / stride; int hi = ox + pad; int ix1 = hi < 0 ? -1 : hi / stride;
    if (ix1 > in_w - 1) ix1 = in_w - 1;
    for (int oc = 0; oc < cout; ++oc) {
      volatile TAcc* o = scratch + ox * cout + oc;
      *o = 0;
      for (int ix = ix0; ix <= ix1; ++ix) {
        const int fx = ox + pad - ix * stride;
        const TIn* in = input + ix * cin;
        const int8_t* fl = filter + (oc * fw + fx) * cin;
        for (int ic = 0; ic < cin; ++ic) *o = *o + static_cast<TAcc>((static_cast<int32_t>(in[ic]) + (add_offsets ? in_offset : 0)) * static_cast<int32_t>(fl[ic]));
      }
    }
  }
  TconvFinishQ<TIn, TAcc>(params, mult, shift, bias, scratch, out_w, cout, output, out_offset, add_offsets);
}

// Dispatch by the compile-time variant. For V3 the scratch pointer is unused.
inline void TransposeConvDispatchF32(const ConvParams& params, int in_w, int cin, const float* input, int fw, int cout,
                                     const float* filter, const float* bias, int out_w, float* output) {
#if TCONV_VARIANT == 1
  TransposeConvV1F32(params, in_w, cin, input, fw, cout, filter, bias, out_w, output);
#elif TCONV_VARIANT == 2
  TransposeConvV2F32(params, in_w, cin, input, fw, cout, filter, bias, out_w, output);
#else
  TransposeConvFastF32(params, in_w, cin, input, fw, cout, filter, bias, out_w, output);
#endif
}

template <typename TIn, typename TAcc>
inline void TransposeConvDispatch(const ConvParams& params, const int32_t* mult, const int32_t* shift, int in_w, int cin, const TIn* input,
                                  int fw, int cout, const int8_t* filter, const TAcc* bias, int out_w, TIn* output, int32_t in_offset,
                                  int32_t out_offset, bool add_offsets, TAcc* scratch) {
#if TCONV_VARIANT == 1
  TransposeConvV1<TIn, TAcc>(params, mult, shift, in_w, cin, input, fw, cout, filter, bias, out_w, output, in_offset, out_offset, add_offsets, scratch);
#elif TCONV_VARIANT == 2
  TransposeConvV2<TIn, TAcc>(params, mult, shift, in_w, cin, input, fw, cout, filter, bias, out_w, output, in_offset, out_offset, add_offsets, scratch);
#else
  (void)scratch;
  TransposeConvFast<TIn, TAcc>(params, mult, shift, in_w, cin, input, fw, cout, filter, bias, out_w, output, in_offset, out_offset, add_offsets);
#endif
}

template <typename TAcc>
inline TAcc* TconvScratch(TfLiteContext* context, const OpData& data) {
#if TCONV_VARIANT == 3
  (void)context; (void)data;
  return nullptr;
#else
  return static_cast<TAcc*>(context->GetScratchBuffer(context, data.scratch_buffer_index));
#endif
}

void* TransposeConvInit(TfLiteContext* context, const char* buffer,
                        size_t length) {
  TFLITE_DCHECK(context->AllocatePersistentBuffer != nullptr);
  return context->AllocatePersistentBuffer(context, sizeof(OpData));
}

TfLiteStatus TransposeConvPrepare(TfLiteContext* context, TfLiteNode* node) {
  TFLITE_DCHECK(node->user_data != nullptr);
  TFLITE_DCHECK(node->builtin_data != nullptr);

  OpData* data = static_cast<OpData*>(node->user_data);
  const auto params =
      static_cast<const TfLiteTransposeConvParams*>(node->builtin_data);

  MicroContext* micro_context = GetMicroContext(context);

  TfLiteTensor* output =
      micro_context->AllocateTempOutputTensor(node, kTransposeConvOutputTensor);
  TF_LITE_ENSURE(context, output != nullptr);
  TfLiteTensor* input =
      micro_context->AllocateTempInputTensor(node, kTransposeConvInputTensor);
  TF_LITE_ENSURE(context, input != nullptr);
  TfLiteTensor* filter =
      micro_context->AllocateTempInputTensor(node, kTransposeConvFilterTensor);
  TF_LITE_ENSURE(context, filter != nullptr);

  TF_LITE_ENSURE_MSG(
      context,
      input->type == filter->type ||
          (input->type == kTfLiteInt16 && filter->type == kTfLiteInt8),
      "Hybrid models are not supported on TFLite Micro.");

  // Get height and width of the output.
  const int width = SizeOfDimension(output, 2);
  const int height = SizeOfDimension(output, 1);
  const int filter_width = SizeOfDimension(filter, 2);
  const int filter_height = SizeOfDimension(filter, 1);

  // Dynamically allocate per-channel quantization parameters.
  const int num_channels = filter->dims->data[kTransposeConvQuantizedDimension];
  data->per_channel_output_multiplier =
      static_cast<int32_t*>(context->AllocatePersistentBuffer(
          context, num_channels * sizeof(int32_t)));
  data->per_channel_output_shift =
      static_cast<int32_t*>(context->AllocatePersistentBuffer(
          context, num_channels * sizeof(int32_t)));

  // The fast path is only for 1-D shapes and without 16-bit bias conversion (TCONV_REF forces the reference path for comparison).
  {
    TfLiteTensor* bias_t = micro_context->AllocateTempInputTensor(node, kTransposeConvBiasTensor);
    const bool bias16 = (bias_t != nullptr && bias_t->type == kTfLiteInt16);
    if (bias_t != nullptr) micro_context->DeallocateTempTfLiteTensor(bias_t);
    int ph = 0; { int uw, uh; TfLitePaddingValues pv = ComputePaddingHeightWidth(params->stride_height, params->stride_width, 1, 1, SizeOfDimension(output, 1), width, filter_height, filter_width, params->padding, &uh, &uw); ph = pv.height; }
    data->fast = (input->type == kTfLiteInt8 || input->type == kTfLiteInt16 || input->type == kTfLiteFloat32) && SizeOfDimension(input, 1) == 1 && height == 1 && filter_height == 1 && ph == 0 && !bias16 && SizeOfDimension(input, 0) == 1 && SizeOfDimension(input, 3) <= 256;
#ifdef TCONV_REF
    data->fast = false;
#endif
  }

  // Quantized kernels use an int32 scratch buffer.
  if ((!data->fast || TCONV_VARIANT != 3) && input->type == kTfLiteInt8) {
    TFLITE_DCHECK(context->RequestScratchBufferInArena != nullptr);
    TFLITE_DCHECK(context->RequestScratchBufferInArena(
                      context,
                      GetTensorShape(output).FlatSize() * sizeof(int32_t),
                      &(data->scratch_buffer_index)) == kTfLiteOk);
  }

  // Quantized 16x8 kernels use an int64 scratch buffer.
  if ((!data->fast || TCONV_VARIANT != 3) && input->type == kTfLiteInt16) {
    TFLITE_DCHECK(context->RequestScratchBufferInArena != nullptr);
    TFLITE_DCHECK(context->RequestScratchBufferInArena(
                      context,
                      GetTensorShape(output).FlatSize() * sizeof(std::int64_t),
                      &(data->scratch_buffer_index)) == kTfLiteOk);
  }

  // All per-channel quantized tensors need valid zero point and scale arrays.
  if (input->type == kTfLiteInt8 || input->type == kTfLiteInt16) {
    TF_LITE_ENSURE_EQ(context, filter->quantization.type,
                      kTfLiteAffineQuantization);

    const auto* affine_quantization =
        static_cast<TfLiteAffineQuantization*>(filter->quantization.params);
    TF_LITE_ENSURE(context, affine_quantization);
    TF_LITE_ENSURE(context, affine_quantization->scale);
    TF_LITE_ENSURE(context, affine_quantization->zero_point);

    TF_LITE_ENSURE(
        context, affine_quantization->scale->size == 1 ||
                     affine_quantization->scale->size ==
                         filter->dims->data[kTransposeConvQuantizedDimension]);
    TF_LITE_ENSURE_EQ(context, affine_quantization->scale->size,
                      affine_quantization->zero_point->size);
  }

  TF_LITE_ENSURE_STATUS(CalculateOpData(context, node, params, width, height,
                                        filter_width, filter_height,
                                        input->type, data));

  // Offsets (zero points)
  data->params.input_offset = -input->params.zero_point;
  data->params.weights_offset = -filter->params.zero_point;
  data->params.output_offset = output->params.zero_point;

  // Stride
  data->params.stride_width = params->stride_width;
  data->params.stride_height = params->stride_height;

#ifdef USE_TFLM_COMPRESSION

  // Compression scratch buffers.
  // These will only be allocated if the tensor is compressed.
  data->filter_scratch_index =
      micro_context->AllocateDecompressionScratchBuffer(
          node, kTransposeConvFilterTensor);
  data->bias_scratch_index = micro_context->AllocateDecompressionScratchBuffer(
      node, kTransposeConvBiasTensor);

#endif  // USE_TFLM_COMPRESSION

  micro_context->DeallocateTempTfLiteTensor(output);
  micro_context->DeallocateTempTfLiteTensor(input);
  micro_context->DeallocateTempTfLiteTensor(filter);
  return kTfLiteOk;
}

TfLiteStatus TransposeConvEval(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteEvalTensor* input =
      tflite::micro::GetEvalInput(context, node, kTransposeConvInputTensor);
  const TfLiteEvalTensor* filter =
      tflite::micro::GetEvalInput(context, node, kTransposeConvFilterTensor);
  const TfLiteEvalTensor* bias =
      (NumInputs(node) == 4)
          ? tflite::micro::GetEvalInput(context, node, kTransposeConvBiasTensor)
          : nullptr;
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kTransposeConvOutputTensor);

#ifdef USE_TFLM_COMPRESSION

  MicroContext* micro_context = GetMicroContext(context);

  const CompressionTensorData* filter_comp_td =
      micro_context->GetTensorCompressionData(node, kTransposeConvFilterTensor);
  const CompressionTensorData* bias_comp_td =
      micro_context->GetTensorCompressionData(node, kTransposeConvBiasTensor);

#endif  // USE_TFLM_COMPRESSION

  TFLITE_DCHECK(node->user_data != nullptr);
  const OpData& data = *(static_cast<const OpData*>(node->user_data));

  TF_LITE_ENSURE_EQ(context, input->type, output->type);

  switch (input->type) {  // Already know in/out types are same.
    case kTfLiteFloat32: {
      const auto& params =
          *(reinterpret_cast<TfLiteConvParams*>(node->builtin_data));
      ConvParams op_params = data.params;
      CalculateActivationRange(params.activation,
                               &op_params.float_activation_min,
                               &op_params.float_activation_max);

      if (data.fast) {
        TransposeConvDispatchF32(op_params, input->dims->data[2], input->dims->data[3], tflite::micro::GetTensorData<float>(input), filter->dims->data[2], filter->dims->data[0],
                             tflite::micro::GetTensorData<float>(filter), tflite::micro::GetOptionalTensorData<float>(bias), output->dims->data[2], tflite::micro::GetTensorData<float>(output));
        break;
      }
      reference_ops::TransposeConv(
          op_params, tflite::micro::GetTensorShape(input),
          tflite::micro::GetTensorData<float>(input),
          tflite::micro::GetTensorShape(filter),
#ifdef USE_TFLM_COMPRESSION
          tflite::micro::GetTensorData<float>(
              micro_context, filter, filter_comp_td, data.filter_scratch_index),
          tflite::micro::GetTensorShape(bias),
          tflite::micro::GetOptionalTensorData<float>(
              micro_context, bias, bias_comp_td, data.bias_scratch_index),
#else   // USE_TFLM_COMPRESSION
          tflite::micro::GetTensorData<float>(filter),
          tflite::micro::GetTensorShape(bias),
          tflite::micro::GetOptionalTensorData<float>(bias),
#endif  // USE_TFLM_COMPRESSION
          tflite::micro::GetTensorShape(output),
          tflite::micro::GetTensorData<float>(output),
          tflite::micro::GetTensorShape(nullptr), nullptr);
      break;
    }
    case kTfLiteInt8: {
      if (data.fast) {
        TransposeConvDispatch<int8_t, int32_t>(data.params, data.per_channel_output_multiplier, data.per_channel_output_shift, input->dims->data[2], input->dims->data[3],
                                           tflite::micro::GetTensorData<int8_t>(input), filter->dims->data[2], filter->dims->data[0], tflite::micro::GetTensorData<int8_t>(filter),
                                           tflite::micro::GetOptionalTensorData<int32_t>(bias), output->dims->data[2], tflite::micro::GetTensorData<int8_t>(output),
                                           data.params.input_offset, data.params.output_offset, true, TconvScratch<int32_t>(context, data));
        break;
      }
      int32_t* scratch_buffer = static_cast<int32_t*>(
          context->GetScratchBuffer(context, data.scratch_buffer_index));
      reference_integer_ops::TransposeConv(
          data.params, data.per_channel_output_multiplier,
          data.per_channel_output_shift, tflite::micro::GetTensorShape(input),
          tflite::micro::GetTensorData<int8_t>(input),
          tflite::micro::GetTensorShape(filter),
#ifdef USE_TFLM_COMPRESSION
          tflite::micro::GetTensorData<int8_t>(
              micro_context, filter, filter_comp_td, data.filter_scratch_index),
          tflite::micro::GetTensorShape(bias),
          tflite::micro::GetOptionalTensorData<int32_t>(
              micro_context, bias, bias_comp_td, data.bias_scratch_index),
#else   // USE_TFLM_COMPRESSION
          tflite::micro::GetTensorData<int8_t>(filter),
          tflite::micro::GetTensorShape(bias),
          tflite::micro::GetOptionalTensorData<int32_t>(bias),
#endif  // USE_TFLM_COMPRESSION
          tflite::micro::GetTensorShape(output),
          tflite::micro::GetTensorData<int8_t>(output),
          tflite::micro::GetTensorShape(nullptr), nullptr, scratch_buffer);
      break;
    }
    case kTfLiteInt16: {
      if (data.fast) {
        TransposeConvDispatch<int16_t, int64_t>(data.params, data.per_channel_output_multiplier, data.per_channel_output_shift, input->dims->data[2], input->dims->data[3],
                                            tflite::micro::GetTensorData<int16_t>(input), filter->dims->data[2], filter->dims->data[0], tflite::micro::GetTensorData<int8_t>(filter),
                                            tflite::micro::GetOptionalTensorData<int64_t>(bias), output->dims->data[2], tflite::micro::GetTensorData<int16_t>(output), 0, 0, false, TconvScratch<int64_t>(context, data));
        break;
      }
      auto* scratch_buffer = static_cast<int64_t*>(
          context->GetScratchBuffer(context, data.scratch_buffer_index));
      if (bias != nullptr && bias->type == kTfLiteInt16) {
        auto* bias_converted_buffer =
            static_cast<int64_t*>(context->GetScratchBuffer(
                context, data.bias_converted_buffer_index));
        const int16_t* const bias_int16_data =
#ifdef USE_TFLM_COMPRESSION
            tflite::micro::GetTensorData<int16_t>(
                micro_context, bias, bias_comp_td, data.bias_scratch_index);
#else   // USE_TFLM_COMPRESSION
            static_cast<int16_t*>(bias->data.data);
#endif  // USE_TFLM_COMPRESSION
        for (int i = 0; i < tflite::micro::GetTensorShape(bias).FlatSize();
             i++) {
          bias_converted_buffer[i] = bias_int16_data[i];
        }
        reference_integer_ops::TransposeConv(
            data.params, data.per_channel_output_multiplier,
            data.per_channel_output_shift, tflite::micro::GetTensorShape(input),
            tflite::micro::GetTensorData<int16_t>(input),
            tflite::micro::GetTensorShape(filter),
#ifdef USE_TFLM_COMPRESSION
            tflite::micro::GetTensorData<int8_t>(micro_context, filter,
                                                 filter_comp_td,
                                                 data.filter_scratch_index),
#else   // USE_TFLM_COMPRESSION
            tflite::micro::GetTensorData<int8_t>(filter),
#endif  // USE_TFLM_COMPRESSION
            tflite::micro::GetTensorShape(bias), bias_converted_buffer,
            tflite::micro::GetTensorShape(output),
            tflite::micro::GetTensorData<int16_t>(output),
            tflite::micro::GetTensorShape(nullptr), nullptr, scratch_buffer);
      } else {
        reference_integer_ops::TransposeConv(
            data.params, data.per_channel_output_multiplier,
            data.per_channel_output_shift, tflite::micro::GetTensorShape(input),
            tflite::micro::GetTensorData<int16_t>(input),
            tflite::micro::GetTensorShape(filter),
#ifdef USE_TFLM_COMPRESSION
            tflite::micro::GetTensorData<int8_t>(micro_context, filter,
                                                 filter_comp_td,
                                                 data.filter_scratch_index),
            tflite::micro::GetTensorShape(bias),
            tflite::micro::GetOptionalTensorData<int64_t>(
                micro_context, bias, bias_comp_td, data.bias_scratch_index),
#else   // USE_TFLM_COMPRESSION
            tflite::micro::GetTensorData<int8_t>(filter),
            tflite::micro::GetTensorShape(bias),
            tflite::micro::GetOptionalTensorData<int64_t>(bias),
#endif  // USE_TFLM_COMPRESSION
            tflite::micro::GetTensorShape(output),
            tflite::micro::GetTensorData<int16_t>(output),
            tflite::micro::GetTensorShape(nullptr), nullptr, scratch_buffer);
      }
      break;
    }
    default:
      MicroPrintf("Type %s (%d) not supported.", TfLiteTypeGetName(input->type),
                  input->type);
      return kTfLiteError;
  }
  return kTfLiteOk;
}

}  // namespace

TFLMRegistration Register_TRANSPOSE_CONV_ACT_FIX() {
  return tflite::micro::RegisterOp(TransposeConvInit, TransposeConvPrepare,
                                   TransposeConvEval);
}

}  // namespace tflite
