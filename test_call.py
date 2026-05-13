from detector.notifications import trigger_phone_call
import os
import sys

# Add project root to sys.path so we can import detector
sys.path.append(os.getcwd())

print("Testing Twilio Call with FORCE=True...")
result = trigger_phone_call(force=True)
if result:
    print("Call triggered successfully!")
else:
    print("Call failed. Check the console output above for errors.")
