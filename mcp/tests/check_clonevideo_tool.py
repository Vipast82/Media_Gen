"""5.46.0: create_clone_music_video argument checks, saved characters with a full-body photo and consent."""
import json, os, sys, tempfile, subprocess
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))
from pathlib import Path
from PIL import Image
import server as S
import bodymotion as B
import story
ok = 0
def check(c, msg):
    global ok
    assert c, msg
    ok += 1
tmp = Path(tempfile.mkdtemp())
S.STATE_DIR = tmp
Image.new("RGB", (600, 1000), (120, 90, 60)).save(tmp / "me.png")
Image.new("RGB", (600, 1000), (60, 90, 120)).save(tmp / "body.png")
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=d=60", str(tmp / "song.wav")], check=True)
S._media = lambda ref, kind, what: str(ref)
B.likeness_check = lambda p: None
S.library_names = lambda: ["personal"]
try:
    story.save_character("personal", "Sherry", "blonde, red dress", image=str(tmp / "me.png"), real_person=True,
                         likeness_consent=False)
    check(False, "consent")
except ValueError as e:
    check("likeness_consent" in str(e), "a real person's photo needs consent")
rec = story.save_character("personal", "Sherry", "blonde, red dress", image=str(tmp / "me.png"),
                           body_image=str(tmp / "body.png"), real_person=True, likeness_consent=True)
check(Path(rec["body_image"]).is_file() and Path(rec["image"]).is_file(), "both photos kept")
rec2 = story.save_character("personal", "Sherry", "blonde, red dress, boots")
check(rec2.get("body_image") == rec["body_image"] and rec2["likeness_consent"], "kept on update")
try:
    S.capture_job("create_clone_music_video", song=str(tmp / "song.wav"), characters=["Sherry"], library="personal",
                  likeness_consent=False)
    check(False, "consent")
except ValueError as e:
    check("likeness_consent" in str(e), "the tool needs consent")
j = S.capture_job("create_clone_music_video", song=str(tmp / "song.wav"), library="personal", likeness_consent=True,
                  characters=["Sherry", {"name": "Rodney", "photo": str(tmp / "me.png")}],
                  parts=[{"start": 0, "end": 10, "who": "dance"}, {"start": 10, "end": 30, "who": "sherry"},
                         {"start": 30, "end": 60, "who": "Both"}], broll=["a snowy barn"])
p = j["params"]
check(p["characters"][0]["body_photo"].endswith("_body.png") and p["characters"][1]["body_photo"] == str(tmp / "me.png"),
      "saved full-body photo used; a photo alone serves both")
check([x["who"] for x in p["parts"]] == ["dance", "Sherry", "both"] and p["broll"] == ["a snowy barn"], "parts and b-roll")
try:
    S.capture_job("create_clone_music_video", song=str(tmp / "song.wav"), library="personal", likeness_consent=True,
                  characters=["Sherry"], parts=[{"start": 0, "end": 10, "who": "Bob"}])
    check(False, "who")
except ValueError as e:
    check("who must be" in str(e), "an unknown singer in parts is refused")
B.likeness_check = lambda p: "the photo looks like a well-known public figure (Somebody)"
try:
    S.capture_job("create_clone_music_video", song=str(tmp / "song.wav"), library="personal", likeness_consent=True,
                  characters=["Sherry"])
    check(False, "famous")
except ValueError as e:
    check("public figure" in str(e), "a public figure is refused")
print(f"check_clonevideo_tool: {ok} checks passed")
