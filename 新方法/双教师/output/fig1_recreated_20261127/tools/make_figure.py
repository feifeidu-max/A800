"""Rebuild the supplied support-guided readout diagram as editable SVG."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from html import escape
from pathlib import Path

SCALE = 0.9
WIDTH, HEIGHT = 540, 208.8
INK = "#203348"
BLUE_LINE, BLUE_FILL = "#607D9C", "#ECF2FA"
GREEN_LINE, GREEN_FILL = "#238777", "#E7F4EF"
AMBER_LINE, AMBER_FILL = "#B78338", "#FFF3DF"
COLORS = ["#5B9CDD", "#ED9A42", "#7CB89A", "#9D75C6"]
OUT: list[str] = []
NODES: list[dict] = []
EDGES: list[dict] = []
CONTAINERS: list[dict] = []


def f(value: float) -> str:
    return f"{value * SCALE:.3f}".rstrip("0").rstrip(".")


def put(value: str) -> None:
    OUT.append(value)


def rect(x, y, w, h, fill="white", stroke=BLUE_LINE, r=5, sw=0.55):
    sw = max(sw, 0.3) if sw else 0
    put(f'<rect x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" rx="{f(r)}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')


def text(x, y, value, size=7, bold=False, anchor="start", fill=INK, italic=False):
    weight = ' font-weight="700"' if bold else ''
    style = ' font-style="italic"' if italic else ''
    put(f'<text x="{f(x)}" y="{f(y)}" font-size="{f(size)}" fill="{fill}" text-anchor="{anchor}"{weight}{style}>{escape(value)}</text>')


def path(d, stroke=INK, sw=0.6, fill="none", marker=None, dash=False):
    import re
    scaled = re.sub(r"-?(?:\d*\.\d+|\d+)", lambda m: f(float(m.group())), d)
    extra = f' marker-end="url(#{marker})"' if marker else ''
    if dash:
        extra += ' stroke-dasharray="2.6 2.1"'
    put(f'<path d="{scaled}" stroke="{stroke}" stroke-width="{sw}" fill="{fill}" stroke-linecap="round" stroke-linejoin="round"{extra}/>')


def symbol_start(name):
    put(f'<g data-symbol="{name}">')


def end():
    put('</g>')


def lock(x, y, size=8):
    symbol_start("padlock")
    path(f'M{x+size*.22} {y+size*.48} V{y+size*.29} C{x+size*.22} {y-size*.01} {x+size*.78} {y-size*.01} {x+size*.78} {y+size*.29} V{y+size*.48}', INK, 0.9)
    rect(x+size*.08, y+size*.4, size*.84, size*.65, INK, INK, 1.2, 0.25)
    put(f'<circle cx="{f(x+size*.5)}" cy="{f(y+size*.65)}" r="{f(size*.10)}" fill="white"/>')
    path(f'M{x+size*.5} {y+size*.66} V{y+size*.84}', "white", 0.55)
    end()


def bars(x, y, w, h, fractions=(.92, .58, .39, .22), axis=True):
    symbol_start("probability-bars")
    if axis:
        path(f'M{x-1.7} {y-1} V{y+h+1}', INK, .4)
    gap = 1.7
    bh = (h-3*gap)/4
    for i, (ratio, color) in enumerate(zip(fractions, COLORS)):
        rect(x, y+i*(bh+gap), w*ratio, bh, color, color, 0, .25)
        path(f'M{x+.7} {y+i*(bh+gap)+.75} H{x+w*ratio-.8}', "#FFFFFF", .18)
    end()


def grid(x, y, w, h, color="blue", rows=4, cols=4):
    symbol_start("classifier-matrix")
    palette = ["#DBEAFB", "#C7DDF6", "#B4CFF0", "#E7F0FD"] if color == "blue" else ["#DAEFE6", "#C2E2D3", "#ADD7C4", "#E3F3EB"]
    border = "#4884BF" if color == "blue" else "#348E72"
    for row in range(rows):
        for col in range(cols):
            rect(x+col*w/cols, y+row*h/rows, w/cols, h/rows, palette[(row+2*col)%4], border, 0, .25)
    rect(x,y,w,h,"none",border,0,.55)
    end()


def brace(x, y, h):
    symbol_start("grouping-brace")
    path(f'M{x} {y} C{x+3.5} {y} {x+3.5} {y+2} {x+3.5} {y+7} V{y+h*.43} Q{x+3.5} {y+h*.5} {x+6} {y+h*.5} Q{x+3.5} {y+h*.5} {x+3.5} {y+h*.57} V{y+h-7} Q{x+3.5} {y+h} {x} {y+h}',INK,.65)
    end()


def node_start(identifier, label, x, y, w, h, fill, stroke, role="existing", parent=None, title=True):
    NODES.append({"id":identifier,"label":label,"kind":"module","role":role, **({"parent":parent} if parent else {}), "symbol":"editable vector motifs"})
    attr = f' data-parent="{parent}"' if parent else ''
    put(f'<g id="n:{identifier}" data-kind="node" data-role="{role}"{attr}>')
    rect(x,y,w,h,fill,stroke,5,.55)
    if title:
        text(x+w/2,y+9.4,label,8.2,True,"middle")


def container_start(identifier, label, x, y, w, h, fill, stroke, role="existing"):
    CONTAINERS.append({"id":identifier,"label":label,"kind":"solid","role":role})
    put(f'<g id="c:{identifier}" data-kind="container" data-role="{role}">')
    rect(x,y,w,h,fill,stroke,5,.55)
    text(x+w/2,y+9.4,label,8.2,True,"middle")
    end()


def edge(identifier, source, target, d, color=INK, sw=1.05, dashed=False, label=None, label_at=None):
    EDGES.append({"id":identifier,"from":source,"to":target,"kind":"control" if dashed else "data","style":"dashed" if dashed else "solid","label":label or "", "weight":"thin" if sw<.7 else "main"})
    put(f'<g id="e:{identifier}" data-kind="edge" data-from="{source}" data-to="{target}" data-edge-kind="{"control" if dashed else "data"}">')
    path(d,color,sw,marker="arrow-green" if dashed else ("arrow-small" if sw<.7 else "arrow"),dash=dashed)
    if label and label_at:
        text(*label_at,label,7,False,fill=color)
    end()


def load_scene_module():
    module_path = Path(__file__).with_name("scene_cloud.py")
    spec = importlib.util.spec_from_file_location("scene_cloud", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.draw_scene


def make(out_dir: Path, preview_only=False):
    draw_scene = load_scene_module()
    def scene(x,y,w,h,mode="semantic",detail="small",seed=11):
        symbol_start("schematic-room-point-cloud")
        put(draw_scene(x*SCALE,y*SCALE,w*SCALE,h*SCALE,mode=mode,detail=detail,seed=seed))
        end()
    def card(x,y,w,h,tab=None,highlight=False,seed=11):
        symbol_start("scene-card")
        rect(x,y,w,h,"#FFFFFF","#C18B31" if highlight else "#9DA9B0",3,1.0 if highlight else .42)
        if tab:
            path(f'M{x+1.8} {y+1.8} H{x+10} L{x+1.8} {y+8} Z',tab,0,tab)
        scene(x+1.7,y+1.7,w-3.4,h-3.4,seed=seed)
        end()
    OUT.clear(); NODES.clear(); EDGES.clear(); CONTAINERS.clear()
    put(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" width="{WIDTH}pt" height="{HEIGHT}pt" font-family="Inter, Roboto, Arimo, sans-serif" font-size="6.3" data-spec="support-guided-readout-recreated" data-spec-version="1">')
    put('<title>Support-guided readout: support setup and query inference</title>')
    put('<desc>Editable vector recreation from the user-provided reference. Point clouds are schematic. The encoder and source head remain frozen. Dashed green arrows transfer fitted parameters.</desc>')
    put('<defs><marker id="arrow" viewBox="0 0 6 6" markerWidth="4.5" markerHeight="4.5" refX="5.4" refY="3" orient="auto" markerUnits="userSpaceOnUse"><path d="M0 .3 L5.6 3 L0 5.7 Z" fill="#203348"/></marker><marker id="arrow-small" viewBox="0 0 6 6" markerWidth="3.2" markerHeight="3.2" refX="5.4" refY="3" orient="auto" markerUnits="userSpaceOnUse"><path d="M0 .4 L5.6 3 L0 5.6 Z" fill="#203348"/></marker><marker id="arrow-green" viewBox="0 0 6 6" markerWidth="4.3" markerHeight="4.3" refX="5.4" refY="3" orient="auto" markerUnits="userSpaceOnUse"><path d="M0 .3 L5.6 3 L0 5.7 Z" fill="#238777"/></marker></defs>')
    rect(0,0,600,232,"white","none",0,0)
    put('<g id="l:support-stage" data-kind="lane" data-order="0">')
    rect(1,3,598,122,"#F5F7FC","none",7,0)
    end()
    put('<g id="l:query-stage" data-kind="lane" data-order="1">')
    rect(1,132,598,99,"#F2F8F5","none",7,0)
    end()
    container_start("source-model","Frozen model",153,18,94,80,BLUE_FILL,BLUE_LINE)
    container_start("calibration","Calibrate & refit",456,18,137,82,AMBER_FILL,AMBER_LINE,"novel")

    edge("support-forward","supports","source-model","M137 59 H152")
    edge("support-features","source-model","ridge","M247 59 H261")
    edge("ridge-calibration","ridge","calibration","M441 59 H455")
    edge("support-labels","supports","ridge","M76 98 V115 Q76 118 80 118 H296 Q300 118 300 114 V99",sw=.55,label="Support labels & scene information",label_at=(97,115.5))
    edge("source-probabilities","source-support-head","calibration","M221 90 V108 Q221 112 225 112 H496 Q500 112 500 108 V101",sw=.55,label="Source-model probabilities",label_at=(335,110))
    edge("readout-parameters","calibration","readout","M515 100 V123 Q515 126 511 126 H318 Q315 126 315 130 V133 Q315 137 311 137 H305 Q302 137 302 141 V148",GREEN_LINE,.65,True,label="W, T",label_at=(319,136))
    edge("fusion-parameter","calibration","fusion","M535 100 V128 Q535 131 531 131 H437 Q433 131 433 135 V152",GREEN_LINE,.65,True,label="α",label_at=(437,142))
    edge("query-forward","query","encoder","M118 186 H132")
    edge("feature-to-readout","encoder","readout","M226 186 H233 Q237 186 237 182 V170 Q237 167 241 167 H251")
    edge("feature-to-source","encoder","source-query-head","M226 186 H233 Q237 186 237 190 V201 Q237 204 241 204 H251")
    edge("readout-fusion","readout","fusion","M351 167 H361 Q365 167 365 171 V182 Q365 186 369 186 H376")
    edge("source-fusion","source-query-head","fusion","M351 204 H361 Q365 204 365 200 V190 Q365 186 369 186 H376")
    edge("joint-output","fusion","output","M482 186 H496")

    node_start("supports","Labeled supports",18,18,119,80,"#FFFFFF",BLUE_LINE,"external")
    card(69,36,62,40,COLORS[3],seed=13)
    card(48,44,63,41,COLORS[0],seed=12)
    card(25,52,68,42,GREEN_LINE,seed=11)
    end()

    lock(232,23,7.7)
    node_start("support-encoder","Encoder",160,36,81,23,"#F8FAFD","#94A4B5",parent="source-model",title=False)
    text(164,49.5,"Encoder",7,True)
    symbol_start("feature-vector")
    for i in range(5):
        rect(203+i*4.4,41,4.4,13,"#8FB8E6" if i%2==0 else "#DDEBFB","#5E91C5",0,.32)
    end()
    text(229.5,49.5,"…",7,True)
    end()
    node_start("source-support-head","Source head",160,63,81,27,"#F8FAFD","#94A4B5",parent="source-model",title=False)
    text(164,78.5,"Source head",7,True)
    bars(210,68,26,17,(.95,.58,.34,.21))
    end()

    node_start("ridge","Balanced ridge",263,18,178,80,GREEN_FILL,GREEN_LINE,"novel")
    for i in range(3):
        yy=31+i*21.5
        card(271,yy,36,19.5,seed=21+i)
        symbol_start("evidence-arrow")
        path(f'M313 {yy+10} H320',sw=.65,marker="arrow-small")
        end()
        bars(327,yy+2.6,25,15,(.95,.58,.36,.22))
    brace(355,34,57)
    text(400,42,"Class + scene",7,True,"middle")
    text(400,50,"balance",7,True,"middle")
    grid(370,58,24,24,"blue")
    symbol_start("ridge-solve")
    path('M399 70 H407',sw=.8,marker="arrow-small")
    end()
    grid(413,58,22,24,"green")
    end()

    node_start("holdouts","Support holdouts",460,33,67,52,"#FFFCF5","#9FA9AE","novel",parent="calibration",title=False)
    card(484,39,40,25,seed=31)
    card(478,42,42,25,seed=32)
    card(472,46,44,28,GREEN_LINE,True,33)
    text(493.5,81,"Support holdouts",7,True,"middle")
    end()
    node_start("refit","All-support refit",529,33,61,52,"#FFFCF5","#9FA9AE","novel",parent="calibration",title=False)
    grid(545.5,44,28,26,"green")
    text(559.5,81,"All-support refit",7,True,"middle")
    end()
    put('<g id="a:selected-parameters" data-kind="annotation" data-anchor="calibration">')
    rect(503,87.5,43,10,"#FFFCF5",AMBER_LINE,3,.45)
    text(524.5,95,"W, T, α",7,True,"middle",italic=True)
    end()

    node_start("query","Query scene",14,154,104,66,"#FFFFFF","#8C979F","external")
    scene(18,164,96,54,"rgb","full",11)
    end()
    node_start("encoder","Frozen encoder",133,154,93,66,BLUE_FILL,BLUE_LINE)
    lock(212,158,7)
    symbol_start("feature-extraction")
    for i in range(3):
        x=144+i*14.5; y=185+i*1.8
        path(f'M{x} {y} l14 -13 l3 1 v28 l-14 13 l-3 -1 Z',BLUE_LINE,.5,"#DBE9FA")
        path(f'M{x+3} {y+1} l14 -13 v28 l-14 13 Z',BLUE_LINE,.5,"#93B9E7")
    path('M194 192 H201',sw=.65,marker="arrow-small")
    for i in range(7):
        rect(207,174+i*4,10,4,"#8FB8E6" if i%2==0 else "#DDEBFB","#5E91C5",0,.32)
    end()
    text(212,210,"…",7,True,"middle")
    end()

    node_start("readout","Calibrated readout",252,150,99,33,GREEN_FILL,GREEN_LINE,"novel")
    grid(266,163,22,15,"green",3,4)
    symbol_start("readout-mapping")
    path('M297 170.5 H305',sw=.65,marker="arrow-small")
    end()
    bars(316,163,28,15,(.94,.57,.37,.22))
    end()
    node_start("source-query-head","Frozen source head",252,188,99,33,BLUE_FILL,BLUE_LINE,title=False)
    text(298,197.4,"Frozen source head",8.2,True,"middle")
    lock(340,192,6.5)
    bars(288,200,35,17,(.94,.63,.37,.22))
    end()

    node_start("fusion","Probability fusion",377,154,105,66,GREEN_FILL,GREEN_LINE,"novel")
    bars(391,170,25,15,(.85,.52,.34,.19))
    bars(391,191,25,15,(.95,.57,.34,.22))
    brace(420,171,35)
    symbol_start("probability-mixture")
    path('M430 188 H437',sw=.7,marker="arrow-small")
    end()
    bars(445,177,30,21,(.94,.58,.36,.22))
    text(429.5,214,"(1 − α) source + α readout",7,True,"middle")
    end()
    node_start("output","Base + novel",497,154,96,66,"#FFFFFF","#8C979F","external")
    scene(501,166,88,51,"semantic","full",11)
    end()

    put('<g id="a:phase-titles" data-kind="annotation">')
    text(9,12,"Support setup",11.5,True)
    text(97,11,"Once per registration",7)
    text(9,142,"Query inference",11.5,True)
    text(112,141,"Shared across scenes",7)
    end()
    put('</svg>')
    out_dir.mkdir(parents=True,exist_ok=True)
    svg=out_dir/'fig1.svg'
    svg.write_text('\n'.join(OUT),encoding='utf-8')
    spec={
        "meta":{
            "id":"support-guided-readout-recreated", "title":"Support-guided readout on a frozen scene model", "family":"ai", "venue":"aaai", "kind":"architecture", "figure_kind":"whole-system", "column":"double", "width_pt":WIDTH, "max_height_pt":HEIGHT,"template":"ai","direction":"left-right", "palette":"custom","font":"inter","language":"en","version":1,
            "ai":{"kinds":["stage-pipeline","model-anatomy"],"subfield":"vision","arrangement":"bands","grouping":["framed-boxes","tinted-regions","whitespace"],"samples":"none","materials":["User-provided two-band diagram; vector schematic room clouds reconstructed from that illustration."],"notes":"User explicitly selected the reference image and requested faithful recreation. Scene cards are schematic, not experimental data. Two-band layout and selected image supersede template selection."},
            "caption_draft":"Support-guided readout on a frozen scene model. Class- and scene-balanced fitting and support-side holdouts calibrate a reusable readout. Query inference fuses its predictions with the frozen source head in the same base–novel vocabulary. Dashed arrows transfer fitted parameters; point clouds are schematic.",
            "open_questions":[],"notes":"Reference-matched composition. Natural page size 540 × 208.8 pt, 6.3 pt minimum type. Frozen model is shared between support and query. Source-probability edge corrected to originate at the source head. Intentional lint advice: shared branch junctions, reference-matched phase-title hierarchy, schematic cell and dot colors, and thin white bar highlights."},
        "containers":CONTAINERS,"nodes":NODES,"edges":EDGES,
        "lanes":[{"id":"support-stage","label":"Support setup","kind":"phase","order":0},{"id":"query-stage","label":"Query inference","kind":"phase","order":1}],
        "annotations":[{"id":"selected-parameters","text":"W, T, α","anchor":"calibration"},{"id":"phase-titles","text":"Support setup; Query inference"}],
        "legend":{"mode":"none"},
        "style_overrides":{"palette_roles":{"canvas":"#FFFFFF","module":BLUE_FILL,"module-alt":[GREEN_FILL,AMBER_FILL],"stroke":BLUE_LINE,"text":INK,"accent":GREEN_LINE},"font_size_pt":{"label":6.3,"small":6.3,"title":10.35}},
        "notes":"Vector recreation requested by user. All scene dots are schematic SVG geometry. No manuscript, remote project or submission has been overwritten. Probability bars illustrate the interface and do not encode measured confidence values."}
    (out_dir/'spec.json').write_text(json.dumps(spec,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Wrote {svg}; nodes={len(NODES)}, edges={len(EDGES)}, bytes={svg.stat().st_size}')


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out-dir',type=Path,default=Path(__file__).resolve().parents[1])
    args=parser.parse_args()
    make(args.out_dir)
