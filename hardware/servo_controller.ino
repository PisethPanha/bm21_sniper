#include <Servo.h>

Servo azServo;
Servo elServo;

const int azPin = 9;
const int elPin = 10;

void setup() {
  Serial.begin(9600);
  
  azServo.attach(azPin);
  elServo.attach(elPin);

  // Initialize servos to default position
  azServo.write(90);
  elServo.write(45);
  
  Serial.println("System Ready. Waiting for target parameters...");
}

void loop() {
  if (Serial.available() > 0) {
    String data = Serial.readStringUntil('\n');
    data.trim(); // Remove whitespace/newline characters

    if (data.startsWith("AZ:") && data.indexOf(",EL:") > 0) {
      int commaIndex = data.indexOf(',');
      
      String azStr = data.substring(3, commaIndex);
      String elStr = data.substring(commaIndex + 4);
      
      float az = azStr.toFloat();
      float el = elStr.toFloat();

      // Ensure Elevation stays between 0-90
      el = constrain(el, 0.0, 90.0);
      
      // Standard RC servos map from 0 to 180 degrees.
      // If we need to map a 360 azimuth system to a 180 servo, 
      // we might divide by 2 or constrain. For this prototype, we constrain to 0-180.
      float servoAz = constrain(az, 0.0, 180.0); 
      
      azServo.write((int)servoAz);
      elServo.write((int)el);
      
      Serial.print("SUCCESS: Actuators moved to AZ=");
      Serial.print(servoAz);
      Serial.print(" EL=");
      Serial.println(el);
    } else {
      Serial.println("ERROR: Invalid payload format. Expected AZ:xxx.x,EL:yyy.y");
    }
  }
}
