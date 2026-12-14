import json
import urllib.request

BASE_URL = "http://127.0.0.1:8000"

print("1. Testing GET / ...")
req = urllib.request.Request(f"{BASE_URL}/")
with urllib.request.urlopen(req) as resp:
    html = resp.read().decode("utf-8")
    print(f"Status: {resp.status}, HTML length: {len(html)}")
    assert "AeroCosmos" in html
    assert "Surface Heatmap" in html
    assert "Geological Formation & Mineral Classification" in html
    print("PASS: Homepage HTML loads with Heatmap and Geology cards!")

print("\n2. Testing POST /api/analyze-sample with 'namib' ...")
sample_payload = json.dumps({"sample_id": "namib", "mode": "earth"}).encode("utf-8")
req = urllib.request.Request(
    f"{BASE_URL}/api/analyze-sample",
    data=sample_payload,
    headers={"Content-Type": "application/json"}
)
with urllib.request.urlopen(req) as resp:
    data = json.loads(resp.read().decode("utf-8"))["data"]
    print("Headline:", data.get("headline"))
    print("Location Identified:", data["report"].get("location_identified"))
    print("Satellite:", data["report"].get("capturing_satellite"))
    print("Editorial Story:", data.get("editorial_story"))
    print("Real-World Context:", data.get("real_world_context"))
    print("Key Findings:", data["report"].get("key_findings"))
    print("Rock Geology:", data.get("rock_geology"))
    print("Coverages:", data.get("coverages"))
    print("Default Grounding:", data.get("default_grounding"))
    image_id = data["image_id"]
    print("Image ID:", image_id)

print("\n3. Testing POST /api/ground for 'river' ...")
ground_payload = json.dumps({"image_id": image_id, "query": "river"}).encode("utf-8")
req = urllib.request.Request(
    f"{BASE_URL}/api/ground",
    data=ground_payload,
    headers={"Content-Type": "application/json"}
)
with urllib.request.urlopen(req) as resp:
    ground_res = json.loads(resp.read().decode("utf-8"))
    print("Ground Status:", ground_res.get("status"))
    print("Boxes Count:", ground_res.get("boxes_count"))
    print("Boxes:", ground_res.get("boxes"))
    # Verify no -90 in boxes
    for b in ground_res.get("boxes", []):
        assert "-90" not in str(b.get("label")), "Deg angle label leaked into box!"
    print("PASS: Grounding for 'river' succeeded without (-90°)!")

print("\n4. Testing POST /api/heatmap for 'rock' layer ...")
heat_payload = json.dumps({"image_id": image_id, "layer": "rock", "alpha": 0.65}).encode("utf-8")
req = urllib.request.Request(
    f"{BASE_URL}/api/heatmap",
    data=heat_payload,
    headers={"Content-Type": "application/json"}
)
with urllib.request.urlopen(req) as resp:
    heat_res = json.loads(resp.read().decode("utf-8"))
    print("Heatmap Status:", heat_res.get("status"))
    print("Layer:", heat_res.get("layer"))
    print("PASS: Heatmap layer switch succeeded!")

print("\n5. Testing POST /api/vqa ...")
vqa_payload = json.dumps({
    "image_id": image_id,
    "question": "Why is the sand reddish orange and what role does the river play?"
}).encode("utf-8")
req = urllib.request.Request(
    f"{BASE_URL}/api/vqa",
    data=vqa_payload,
    headers={"Content-Type": "application/json"}
)
with urllib.request.urlopen(req) as resp:
    vqa_res = json.loads(resp.read().decode("utf-8"))
    print("VQA Question:", vqa_res.get("question"))
    print("VQA Answer:", vqa_res.get("answer"))
    print("PASS: VQA answered successfully!")

print("\nALL VERIFICATION TESTS COMPLETED SUCCESSFULLY!")
