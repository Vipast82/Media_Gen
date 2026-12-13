"""5.46.2: generate_music engine="auto" picks MiniMax for sung English songs when installed, ACE-Step otherwise."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "build"))
import server as S
import engines26 as E
ok = 0
def check(c, msg):
    global ok
    assert c, msg
    ok += 1
S.install_check_off = lambda: False
S._available_models = lambda folder: [E.MINIMAX_DIT] if folder == "diffusion_models" else []
A = S.music_auto_engine
check(A("[verse]\nla la", None, 120, "en", "fast", None) == "minimax", "a sung song: MiniMax")
check(A("", None, 120, "en", "fast", None) == "ace", "no lyrics: ACE")
check(A("[verse]\nla", True, 120, "en", "fast", None) == "ace", "instrumental: ACE")
check(A("[verse]\nla", None, 300, "en", "fast", None) == "ace", "longer than 240 s: ACE")
check(A("[verse]\nla", None, 60, "en", "high", None) == "ace", "quality high asks for ACE SFT")
check(A("[verse]\nla", None, 60, "es", "fast", None) == "ace", "other languages: ACE")
check(A("[verse]\nla", None, 60, "en", "fast", "upload:x.mp3") == "yue2", "cover_of: YuE2")
S._available_models = lambda folder: []
check(A("[verse]\nla", None, 60, "en", "fast", None) == "ace", "MiniMax not installed: ACE")
S._available_models = lambda folder: [E.MINIMAX_DIT]
j = S.capture_job("generate_music", caption="upbeat country, warm female vocal", lyrics="[verse]\nla la la",
                  duration_seconds=60, library="personal")
check(j["workflow"] != "ace", f"the tool routes a sung song away from ACE ({j['workflow']})")
j = S.capture_job("generate_music", caption="calm piano", duration_seconds=60, library="game")
check(j["workflow"] == "ace", "an instrumental stays on ACE")
j = S.capture_job("generate_music", caption="pop", lyrics="[verse]\nla", duration_seconds=60, library="game", engine="ace")
check(j["workflow"] == "ace", "engine='ace' is kept")
# the crossbow case: a count against the description ("twin-valve") also asks for the 3D rebuild
import mesh3d as M
check(M._structural({"verdict": "bad", "problems": [{"what": "3 valve wheels where the expected has 2"}]}) != [],
      "3 wheels where 2 were asked for: rebuild")
print(f"check_5462: {ok} checks passed")
