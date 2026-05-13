from twilio.rest import Client
import time

# ---------------------------------------------------------
# TWILIO SETTINGS
# Get these from: https://www.twilio.com/console
# ---------------------------------------------------------

# Cooldown to avoid spamming calls (e.g., 1 call every 15 seconds for testing)
CALL_COOLDOWN = 60
_last_call_time = 0

def trigger_phone_call(target_numbers, force=False):
    """Triggers a phone call via Twilio if the cooldown has passed"""
    global _last_call_time
    
    current_time = time.time()
    
    # Check cooldown (skip if force=True)
    if not force and (current_time - _last_call_time) < CALL_COOLDOWN:
        print(f"[INFO] Alert skipped (Cooldown active: {int(CALL_COOLDOWN - (current_time - _last_call_time))}s remaining)")
        return False
        
    if not target_numbers:
        print("[WARNING] No target phone number provided. Call skipped.")
        return False

    if isinstance(target_numbers, str):
        target_numbers = [target_numbers]
        
    # Filter out empty or None values
    valid_numbers = [num.strip() for num in target_numbers if num and str(num).strip()]
    if not valid_numbers:
        print("[WARNING] No valid target phone numbers provided. Call skipped.")
        return False

    # Check if credentials are set
    if not TWILIO_ACCOUNT_SID or not TWILIO_AUTH_TOKEN or not TWILIO_FROM_NUMBER:
        print("[WARNING] Twilio credentials not set in detector/notifications.py! Call skipped.")
        return False

    try:
        client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
        
        for target_number in valid_numbers:
            try:
                print(f"[SYSTEM] Initiating Intruder Alert Call to {target_number}...")
                call = client.calls.create(
                    twiml='<Response><Say voice="alice">Warning! Warning! smart CCTV has detected an intruder at your premises. Please check immediately.</Say></Response>',
                    to=target_number,
                    from_=TWILIO_FROM_NUMBER
                )
                print(f"[SUCCESS] Call placed to {target_number}! ID: {call.sid}")
            except Exception as e:
                print(f"[ERROR] Failed to make call to {target_number}: {e}")
                
        _last_call_time = current_time
        return True
        
    except Exception as e:
        print(f"[ERROR] Failed to initialize Twilio client: {e}")
        return False
