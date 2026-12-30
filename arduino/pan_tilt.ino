#include <Servo.h>

Servo pan, tilt;
char line[24];
byte used = 0;

void setup() {
  Serial.begin(115200);
  pan.attach(9);
  tilt.attach(10);
  pan.write(90);
  tilt.write(90);
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n') {
      line[used] = 0;
      int p, t;
      if (sscanf(line, "P%d T%d", &p, &t) == 2) {
        pan.write(constrain(p, 20, 160));
        tilt.write(constrain(t, 50, 130));
      }
      used = 0;
    } else if (used < sizeof(line) - 1) {
      line[used++] = c;
    }
  }
}
