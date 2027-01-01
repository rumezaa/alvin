// mpu_check.ino
// Checks the MPU-6050 wiring. Only uses the built-in Wire library.
//
// Wiring (Uno):  VCC -> 5V   GND -> GND   SDA -> A4   SCL -> A5
//
// Goal: open Tools > Serial Monitor at 115200 baud and see
//   68  (the chip's ID; clone boards may say 70, 72 or 98, also fine)
// then about 20 lines per second: ax ay az
// Lying flat and still: az near 16384 (that's 1 g), ax and ay near 0.
//
// How talking to the MPU-6050 works (I2C):
//   The chip has numbered registers (1 byte each). To WRITE one:
//     Wire.beginTransmission(address); Wire.write(reg); Wire.write(value); Wire.endTransmission();
//   To READ n bytes starting at a register:
//     Wire.beginTransmission(address); Wire.write(reg); Wire.endTransmission(false);
//     Wire.requestFrom(address, n);  then Wire.read() n times
//   (endTransmission(false) keeps the bus, so the read follows right away.)
//
// Registers you need:
//   0x6B PWR_MGMT_1   write 0x00 to wake it up (it powers on asleep)
//   0x1C ACCEL_CONFIG write 0x00 for the +-2 g range
//   0x75 WHO_AM_I     read 1 byte: the chip's ID
//   0x3B ACCEL_XOUT_H read 6 bytes: x high, x low, y high, y low, z high, z low
//                     each axis is a signed 16-bit number: (high << 8) | low

#include <Wire.h>

const uint8_t MPU = 0x68; // I2C address
const uint8_t PWR_MGMT_1 = 0x6B;
const uint8_t ACCEL_CONFIG = 0x1C;
const uint8_t WHO_AM_I = 0x75;
const uint8_t ACCEL_XOUT_H = 0x3B;

void writeReg(uint8_t reg, uint8_t value)
{
  Wire.beginTransmission(MPU);
  Wire.write(reg);
  Wire.write(value);
  Wire.endTransmission();
}

uint8_t readReg(uint8_t reg)
{
  Wire.beginTransmission(MPU);
  Wire.write(reg);
  Wire.endTransmission(false);

  Wire.requestFrom(MPU, (uint8_t)1);

  return Wire.read();
}

void setup()
{
  Serial.begin(115200);
  Wire.begin();

  writeReg(PWR_MGMT_1, 0x00);
  writeReg(ACCEL_CONFIG, 0x00);

  delay(100);

  Serial.println(readReg(WHO_AM_I), HEX);
}

void loop()
{
  // point at x-high, then read all 6 bytes in one go (all from the same measurement)
  Wire.beginTransmission(MPU);
  Wire.write(ACCEL_XOUT_H);
  Wire.endTransmission(false);
  Wire.requestFrom(MPU, (uint8_t)6);

  // each byte into its own variable first, so they are read in order
  uint8_t xh = Wire.read();
  uint8_t xl = Wire.read();
  uint8_t yh = Wire.read();
  uint8_t yl = Wire.read();
  uint8_t zh = Wire.read();
  uint8_t zl = Wire.read();

  int16_t ax = (xh << 8) | xl;
  int16_t ay = (yh << 8) | yl;
  int16_t az = (zh << 8) | zl;

  // one line per reading: "ax ay az"
  Serial.print(ax);
  Serial.print(' ');
  Serial.print(ay);
  Serial.print(' ');
  Serial.println(az);

  delay(50);
}
