#!/usr/bin/env python3
"""Phase 4 / A4: fixed prompt set for calibration (24) / held-out test (8) + the two existing prompts p0, p1.
Tokenised with the FastVideo convention (truncation, max_length 512, add_special_tokens, no padding).

  t5_prompts.py write     -> phase4/prompts.json (text, group, token ids, pieces, length)
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t5_common as C  # noqa: E402
from encode_wan_prompts import PROMPTS as EXISTING  # noqa: E402

LONG_EN = ("A sweeping aerial shot glides over a misty mountain valley at dawn. Pine forests cover the slopes, and a "
           "narrow river winds between grey boulders, reflecting the pale pink sky. The camera slowly descends toward "
           "a small wooden village where smoke rises from chimneys and a few early risers carry baskets along a muddy "
           "path. A dog runs ahead of a child in a red raincoat, splashing through puddles. Birds take off from the "
           "rooftops as the sun breaks through the clouds, turning the mist gold. The light is soft and warm, the "
           "colours are natural and slightly desaturated, with fine film grain. The shot ends on a close-up of dew "
           "drops on a spider web stretched between two fence posts, each drop catching a tiny image of the rising sun. "
           "Calm, contemplative mood, documentary style, 24 frames per second, smooth stabilised motion, no text. "
           "In the background an old woman opens wooden shutters, a bicycle bell rings, and a farmer leads two brown cows "
           "across a stone bridge while swallows dive low over the water and the church clock strikes seven.")
LONG_ZH = ("夜晚的上海外滩,黄浦江两岸灯火通明。镜头从江面上一艘缓缓驶过的游船开始,船上的游客举着手机拍照,"
           "身后是陆家嘴高耸的东方明珠和金茂大厦。微风吹动游客的头发,江水泛起细碎的金色波光。镜头慢慢升高,"
           "越过外滩的万国建筑群,街道上车流如织,霓虹灯的倒影在湿漉漉的路面上闪烁。一位穿着白色连衣裙的年轻女子"
           "站在栏杆旁,回头微笑。画面色调偏冷,蓝色与橙色对比强烈,电影感,浅景深,缓慢推进,真实的城市氛围。")
MIX = ("Close-up of a 老师傅 making 手工拉面 in a small noodle shop in 兰州: he stretches the dough again and again, "
       "flour dust floating in the warm light, steam rising from a big pot of 牛肉汤, customers waiting at wooden tables, "
       "handheld camera, natural lighting, realistic, 4K.")
CAL = [
    "A cat.",
    "Ocean waves at night.",
    "A red sports car drifts around a corner on a wet race track, sparks and spray, low angle tracking shot.",
    "An astronaut floats inside the International Space Station, slowly turning to look out of the window at the Earth below.",
    "一只熊猫坐在竹林里吃竹子,阳光透过竹叶洒下来。",
    "春天的江南水乡,小船从石桥下缓缓划过,岸边桃花盛开,细雨蒙蒙,水墨画风格。",
    MIX,
    "Time-lapse of a city skyline from sunset to night: 18:00, 19:30, 21:00 — lights switch on floor by floor; 3 cranes, 12 skyscrapers, 1 full moon.",
    "!!! BREAKING: rocket launch — T-minus 10, 9, 8 ... 3, 2, 1 — LIFTOFF!!! (slow motion, 120 fps; f/2.8; ISO 100)",
    "rain rain rain rain rain rain rain rain rain rain rain rain on a tin roof, close-up, drops drops drops drops drops",
    "🐶🌻🌅 a puppy in a sunflower field at sunset 🎥✨, happy mood 😊",
    "Москва зимой: снег падает на Красную площадь, люди в тёплых пальто идут мимо собора Василия Блаженного, медленная панорама.",
    "東京の夜、渋谷のスクランブル交差点を大勢の人が渡る。ネオンが雨に濡れた路面に反射し、カメラはゆっくりと上昇する。",
    LONG_EN,
    LONG_ZH,
    "A chef in a busy restaurant kitchen flips vegetables in a flaming wok, then plates the dish with tweezers; overhead shot, then a slow dolly to the pass.",
    "Underwater: a sea turtle swims past a coral reef full of tiny orange fish; sunbeams pierce the blue water; slow, graceful motion.",
    "A vintage 1950s diner, neon sign flickering 'OPEN 24 HRS', a waitress pours coffee, jukebox in the background, warm Kodachrome colours.",
    "Macro shot of a ladybug climbing a blade of grass covered in morning dew, shallow depth of field, soft bokeh.",
    "一位老人在公园里打太极拳,动作缓慢流畅,背景是秋天的银杏树,金黄的叶子随风飘落。",
    "Drone footage: a lone hiker walks along a knife-edge ridge above the clouds; wind; 360° orbit; epic orchestral mood.",
    "A robot made of brass and glass tends a greenhouse full of glowing blue flowers, steampunk style, volumetric light.",
    "Kids play football on a dusty field in a small African village at golden hour; the ball flies toward the camera.",
    "Snow-covered Swiss Alps, a red train crosses a stone viaduct, steam from its chimney, wide shot, crisp winter light.",
]
TEST = [
    "Fireworks.",
    "A hummingbird hovers in front of a purple flower, wings blurred, ultra slow motion, 1000 fps.",
    "夕阳下,一群骆驼穿过金色的沙漠,长长的影子投在沙丘上,远处是古老的城墙。",
    "Street food at night in Bangkok: a vendor grills satay, smoke curls into the neon light, 🍢🔥 crowds pass by, handheld.",
    "Paris, 1920 : une jeune femme en robe noire traverse un pont sur la Seine sous la pluie, parapluie rouge, film noir et blanc.",
    ("A long continuous shot through an old library: tall wooden shelves, ladders, dust in the light beams from tall "
     "windows, a librarian pushes a cart of books, a student falls asleep on an open atlas, the camera drifts past a "
     "globe and a grandfather clock showing 3:15, then out of a window into a sunny courtyard where pigeons scatter. "
     "Warm tones, soft contrast, gentle music mood, slow and steady camera, high detail, realistic textures."),
    "1, 2, 3, 4, 5 — five paper boats float down a gutter stream after the rain; #5 sinks; close-up; 50mm lens.",
    "城市 city 夜景 night view, 车流 traffic light trails, 长曝光 long exposure, 赛博朋克 cyberpunk 风格.",
]


def cmd_write():
    from transformers import T5TokenizerFast
    tok = T5TokenizerFast.from_pretrained(str(C.STAGE / "tokenizer"))
    items = []
    for grp, lst in (("cal", CAL), ("test", TEST), ("p01", [EXISTING["p0"], EXISTING["p1"]])):
        for i, p in enumerate(lst):
            ids = tok([p], truncation=True, max_length=512, add_special_tokens=True)["input_ids"][0]
            name = (f"{grp}{i:02d}" if grp != "p01" else f"p{i}")
            items.append(dict(name=name, group=grp, text=p, L=len(ids), ids=ids, pieces=tok.convert_ids_to_tokens(ids),
                              unk=int(sum(1 for t in ids if t == tok.unk_token_id))))
    Ls = [it["L"] for it in items]
    assert max(Ls) <= 255, max(Ls)
    old = json.loads((C.RES / "embeds" / "tokens.json").read_text())
    for it in items:
        if it["group"] == "p01":
            assert it["ids"] == old[it["name"]]["ids"], it["name"]
    out = dict(convention="tok([prompt], truncation=True, max_length=512, add_special_tokens=True), no padding, no cleaning",
               n=len(items), lengths=Ls, prompts=items)
    (C.P4 / "prompts.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    C.plog(f"A4 prompts: {len(items)} prompts, lengths {sorted(Ls)}, unk tokens {[it['name'] for it in items if it['unk']]}")


if __name__ == "__main__":
    cmd_write()
