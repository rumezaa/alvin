// mpu_stream.ino
// Streams the MPU-6050's acceleration to the laptop at exactly 100 samples per second,
// one line per sample: "ax ay az". The recorder (python/gesture_model/gesture_record.py)
// cuts 3.12 s windows (312 samples) out of this stream.
//
// Wiring (Uno):  VCC -> 5V   GND -> GND   SDA -> A4   SCL -> A5
//
// Differences from mpu_check:
//   - fixed rate: a sample every 10,000 microseconds, timed with micros(), instead of
//     delay(50) (which adds the time spent reading and printing, so the rate drifts)
//   - +-4 g range (8192 = 1 g): fast hand moves can go past 2 g, and a clipped reading
//     loses the shape of the gesture
//   - low-pass filter on (44 Hz): smooths out vibrations faster than we sample, so they
//     don't show up as fake slow wiggles (aliasing)
//   - I2C at 400 kHz instead of 100 kHz, so each read takes less of the 10 ms

#include <Wire.h>

const uint8_t MPU = 0x68;
const uint8_t PWR_MGMT_1 = 0x6B;
const uint8_t CONFIG = 0x1A;
const uint8_t ACCEL_CONFIG = 0x1C;
const uint8_t ACCEL_XOUT_H = 0x3B;

const unsigned long PERIOD_US = 10000;   // 100 samples per second
unsigned long next_t;

void writeReg(uint8_t reg, uint8_t value)
{
  Wire.beginTransmission(MPU);
  Wire.write(reg);
  Wire.write(value);
  Wire.endTransmission();
}

void setup()
{
  Serial.begin(115200);
  Wire.begin();
  Wire.setClock(400000);

  writeReg(PWR_MGMT_1, 0x00);     // wake up
  writeReg(CONFIG, 0x03);         // low-pass filter, 44 Hz
  writeReg(ACCEL_CONFIG, 0x08);   // +-4 g
  delay(100);

  next_t = micros();
}

void loop()
{
  // wait for the next 10 ms tick (the subtraction still works when micros() wraps around)
  while ((long)(micros() - next_t) < 0) {
  }
  next_t += PERIOD_US;

  Wire.beginTransmission(MPU);
  Wire.write(ACCEL_XOUT_H);
  Wire.endTransmission(false);
  Wire.requestFrom(MPU, (uint8_t)6);

  uint8_t xh = Wire.read();
  uint8_t xl = Wire.read();
  uint8_t yh = Wire.read();
  uint8_t yl = Wire.read();
  uint8_t zh = Wire.read();
  uint8_t zl = Wire.read();

  int16_t ax = (xh << 8) | xl;
  int16_t ay = (yh << 8) | yl;
  int16_t az = (zh << 8) | zl;

  Serial.print(ax);
  Serial.print(' ');
  Serial.print(ay);
  Serial.print(' ');
  Serial.println(az);
}
