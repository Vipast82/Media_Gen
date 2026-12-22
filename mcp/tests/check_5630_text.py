"""5.63.0: the lettering check counts words in any order (wrapped hand lettering is not always read in reading order)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build"))
import studio
t = studio.text_match
assert t("Fresh bread 7 am", "Morning Glory Bakery Fresh 7am bread") == 1.0          # the live case: was 0.77
assert t("Sale 50% off", "off 50 Sale") == 1.0
assert t("Morning Glory Bakery", "Norming Glory Bakery 7am Fresh bread") < 0.9       # a wrong letter still fails
assert t("Hello World", "Helo Wrld") < 0.9
assert t("OPEN", "0PEN today") < 0.9
assert t("Exit", "") == 0.0 and t("", "anything") == 1.0
assert t("a cat", "cat") < 1.0                                                        # a missing word is still missing
print("5.63.0 text-match checks ok")
