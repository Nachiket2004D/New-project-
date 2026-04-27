"""
Run this script to find which sarvam-m call format works on your account.
It tries 4 different methods and prints which one succeeds.

Usage: python test_sarvam_chat.py
"""

import requests
from sarvamai import SarvamAI

SARVAM_API_KEY = "YOUR_SARVAM_API_KEY_HERE"   # <-- paste your key here

MESSAGES = [
    {"role": "user", "content": "Say hello in one word."}
]

print("Testing sarvam-m chat API...\n")

# ── Test 1: SDK without model ─────────────────────────────
print("Test 1: SDK — no model param")
try:
    client = SarvamAI(api_subscription_key=SARVAM_API_KEY)
    resp = client.chat.completions(
        messages=MESSAGES,
        max_tokens=50,
    )
    print(f"  ✅ SUCCESS: {resp.choices[0].message.content}\n")
except Exception as e:
    print(f"  ❌ FAILED: {e}\n")

# ── Test 2: SDK with model ────────────────────────────────
print("Test 2: SDK — with model='sarvam-m'")
try:
    client = SarvamAI(api_subscription_key=SARVAM_API_KEY)
    resp = client.chat.completions(
        model="sarvam-m",
        messages=MESSAGES,
        max_tokens=50,
    )
    print(f"  ✅ SUCCESS: {resp.choices[0].message.content}\n")
except Exception as e:
    print(f"  ❌ FAILED: {e}\n")

# ── Test 3: REST with api-subscription-key header ─────────
print("Test 3: REST — api-subscription-key header")
try:
    resp = requests.post(
        "https://api.sarvam.ai/v1/chat/completions",
        headers={
            "api-subscription-key": SARVAM_API_KEY,
            "Content-Type": "application/json",
        },
        json={"model": "sarvam-m", "messages": MESSAGES, "max_tokens": 50},
        timeout=30,
    )
    print(f"  Status: {resp.status_code}")
    print(f"  ✅ SUCCESS: {resp.json()['choices'][0]['message']['content']}\n")
except Exception as e:
    print(f"  ❌ FAILED: {e}\n")

# ── Test 4: REST with Authorization header ────────────────
print("Test 4: REST — Authorization header")
try:
    resp = requests.post(
        "https://api.sarvam.ai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {SARVAM_API_KEY}",
            "Content-Type": "application/json",
        },
        json={"model": "sarvam-m", "messages": MESSAGES, "max_tokens": 50},
        timeout=30,
    )
    print(f"  Status: {resp.status_code}")
    print(f"  ✅ SUCCESS: {resp.json()['choices'][0]['message']['content']}\n")
except Exception as e:
    print(f"  ❌ FAILED: {e}\n")

print("Done! Share which test passed and I'll update the main script.")