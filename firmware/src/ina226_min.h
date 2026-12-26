#pragma once
// Minimal INA226 driver: raw register reads, 0.1 ohm shunt, Current_LSB 25 uA (CAL 2048), Power_LSB 625 uW,
// no averaging, bus and shunt conversion 588 us each, continuous mode. SDA 17, SCL 18, address 0x40.
#include <Arduino.h>
#include <Wire.h>

class Ina226Min {
 public:
  bool begin(uint8_t addr = 0x40) {
    addr_ = addr;
    uint16_t man = 0, die = 0, cal = 0;
    if (!rd(0xFE, &man) || !rd(0xFF, &die)) return false;
    if (man != 0x5449 || die != 0x2260) return false;   // manufacturer "TI", die id of the INA226
    if (!wr(0x00, 0x4000 | (0x3 << 6) | (0x3 << 3) | 0x7)) return false;
    if (!wr(0x05, 2048) || !rd(0x05, &cal) || cal != 2048) return false;
    delay(10);
    return true;
  }
  // Power in mW; a negative value means the read failed (the caller skips that sample).
  float getPower_mW() {
    uint16_t raw = 0;
    if (!rd(0x03, &raw)) { fail_++; return -1.0f; }
    return raw * 0.625f;
  }
  uint32_t failures() const { return fail_; }

 private:
  bool rd(uint8_t reg, uint16_t* v) {
    Wire.beginTransmission(addr_);
    Wire.write(reg);
    if (Wire.endTransmission(false) != 0 || Wire.requestFrom((int)addr_, 2) != 2) return false;
    uint16_t hi = Wire.read(), lo = Wire.read();
    *v = (uint16_t)((hi << 8) | lo);
    return true;
  }
  bool wr(uint8_t reg, uint16_t v) {
    Wire.beginTransmission(addr_);
    Wire.write(reg);
    Wire.write((uint8_t)(v >> 8));
    Wire.write((uint8_t)(v & 0xFF));
    return Wire.endTransmission() == 0;
  }
  uint8_t addr_ = 0x40;
  uint32_t fail_ = 0;
};
