//! Shareable replays (ROADMAP F45): a recording as one self-contained HTML file. The frames are
//! inlined as JSON; a small player written here (no libraries, no network) draws the curves as
//! small multiples with a playhead, plays / scrubs them, and shows the same run as 3-D ribbons
//! (one per value: x time, y value, z series) that can be turned by dragging. Light and dark
//! follow the reader's system and can be switched; right-to-left languages get a mirrored page
//! (time still runs in the reading direction). Labels are in the app's language at export time.
//! The headset player (`xr/`) is separate: this file must open anywhere, offline.

use modeldive_core::{obj, Json};

use crate::lang::{tr, trf};
use crate::recordings::Recording;

/// Text safe inside HTML element content / attribute values.
fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

/// JSON safe inside a `<script>` element.
fn script_json(j: &Json) -> String {
    j.to_compact()
        .replace('&', "\\u0026")
        .replace('<', "\\u003c")
        .replace('>', "\\u003e")
        .replace('\u{2028}', "\\u2028")
        .replace('\u{2029}', "\\u2029")
}

/// The data the player reads: names, per-frame t / step / note and one array per value.
pub fn data(r: &Recording) -> Json {
    let names = r.value_names();
    let series: Vec<Json> = names.iter().take(12).map(|n| Json::Array(r.series(n).into_iter().map(|v| if v.is_finite() { Json::from(v) } else { Json::Null }).collect())).collect();
    obj! {
        "id" => r.id.clone(), "title" => r.title.clone(), "source" => r.source.clone(), "model" => r.model.clone(), "when" => r.when.clone(),
        "seconds" => r.seconds(),
        "names" => Json::Array(names.iter().take(12).map(|n| Json::from(n.as_str())).collect()),
        "t" => Json::Array(r.frames.iter().map(|f| Json::from((f.t * 1000.0).round() / 1000.0)).collect()),
        "step" => Json::Array(r.frames.iter().map(|f| Json::from(f.step as i64)).collect()),
        "note" => Json::Array(r.frames.iter().map(|f| Json::from(f.note.chars().take(160).collect::<String>())).collect()),
        "series" => Json::Array(series),
    }
}

/// The whole page.
pub fn html(r: &Recording) -> String {
    let lang = crate::lang::language();
    let words = obj! {
        "play" => tr("Play"), "pause" => tr("Pause"), "frame" => tr("Frame"), "chart" => tr("Curves"), "space" => tr("3-D"),
        "light" => tr("Light"), "dark" => tr("Dark"), "drag" => tr("Drag to turn, scroll to zoom"), "nodata" => tr("This recording has no values."),
        "step" => tr("Step"), "time" => tr("Time"),
    };
    let title = format!("{} · {}", r.title, tr("Replay"));
    let sub = format!("{} · {} · {} · {}", crate::lang::tr_dyn(&r.source), r.model, r.when, trf("{} frames", &[&r.frames.len().to_string()]));
    let mut page = String::with_capacity(32_000 + r.frames.len() * 64);
    page.push_str(&format!(
        "<!doctype html>\n<html lang=\"{}\" dir=\"{}\">\n<head>\n<meta charset=\"utf-8\">\n<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n<meta name=\"generator\" content=\"ModelDive\">\n<title>{}</title>\n<style>{}</style>\n</head>\n<body>\n",
        lang.code,
        if lang.rtl { "rtl" } else { "ltr" },
        esc(&title),
        CSS
    ));
    page.push_str(&format!(
        "<header><div><h1>{}</h1><p class=\"sub\">{}</p></div><div class=\"tools\"><div class=\"seg\" role=\"tablist\"><button id=\"tab-chart\" role=\"tab\" aria-selected=\"true\">{}</button><button id=\"tab-space\" role=\"tab\" aria-selected=\"false\">{}</button></div><button id=\"theme\" class=\"ghost\"></button></div></header>\n",
        esc(&r.title),
        esc(&sub),
        esc(&tr("Curves")),
        esc(&tr("3-D"))
    ));
    page.push_str("<main><section id=\"chart\" class=\"grid\"></section><section id=\"space\" hidden><canvas id=\"cv\" aria-label=\"3-D\"></canvas><p class=\"hint\" id=\"hint\"></p></section></main>\n");
    page.push_str("<footer><button id=\"play\" class=\"primary\"></button><input id=\"seek\" type=\"range\" min=\"0\" value=\"0\" step=\"1\" aria-label=\"frame\"><span id=\"at\" class=\"mono\"></span></footer>\n<p id=\"note\" class=\"note\"></p>\n");
    page.push_str(&format!("<p class=\"made\">{}</p>\n", esc(&tr("Made with ModelDive. This file works offline; the data is inside it."))));
    page.push_str(&format!("<script id=\"rec\" type=\"application/json\">{}</script>\n", script_json(&data(r))));
    page.push_str(&format!("<script id=\"words\" type=\"application/json\">{}</script>\n", script_json(&words)));
    page.push_str("<script>");
    page.push_str(JS);
    page.push_str("</script>\n</body>\n</html>\n");
    page
}

const CSS: &str = r#"
:root{--bg:#f6f7f9;--surface:#ffffff;--ink:#16181d;--ink2:#4a505c;--muted:#6b7280;--grid:#e3e6eb;--border:#d9dde3;--accent:#2f6fde;--lit:#d9822b;--s0:#2f6fde;--s1:#d9822b;--s2:#2a9d68;--s3:#b4459c;--s4:#7a6ad8;--s5:#c0533a;--s6:#1f8a9c;--s7:#8b7a24;--s8:#5073b8;--s9:#b84c65;--s10:#3e8e41;--s11:#8c564b;color-scheme:light}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#121418;--surface:#1b1e24;--ink:#eceef2;--ink2:#b9bec8;--muted:#8a909c;--grid:#2b2f37;--border:#323742;--accent:#6b9cf0;--lit:#f0a55a;--s0:#6b9cf0;--s1:#f0a55a;--s2:#5cc493;--s3:#d77cc4;--s4:#a397ef;--s5:#e5866d;--s6:#4cc3d9;--s7:#d4c055;--s8:#8aa8e6;--s9:#e07c92;--s10:#72c775;--s11:#c49085;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#121418;--surface:#1b1e24;--ink:#eceef2;--ink2:#b9bec8;--muted:#8a909c;--grid:#2b2f37;--border:#323742;--accent:#6b9cf0;--lit:#f0a55a;--s0:#6b9cf0;--s1:#f0a55a;--s2:#5cc493;--s3:#d77cc4;--s4:#a397ef;--s5:#e5866d;--s6:#4cc3d9;--s7:#d4c055;--s8:#8aa8e6;--s9:#e07c92;--s10:#72c775;--s11:#c49085;color-scheme:dark}
[hidden]{display:none!important}*{box-sizing:border-box}html,body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif}
body{max-width:1100px;margin:0 auto;padding:20px 16px 28px}
header{display:flex;gap:16px;align-items:flex-start;justify-content:space-between;flex-wrap:wrap}
h1{font-size:20px;margin:0 0 2px;font-weight:650}.sub{margin:0;color:var(--muted);font-size:12.5px}
.tools{display:flex;gap:8px;align-items:center}
button{font:inherit;font-size:12.5px;border-radius:7px;border:1px solid var(--border);background:var(--surface);color:var(--ink);padding:6px 12px;cursor:pointer}
button.primary{background:var(--accent);border-color:var(--accent);color:#fff;min-width:84px}
:root[data-theme="dark"] button.primary{color:#0d1016}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]) button.primary{color:#0d1016}}
button.ghost{background:transparent}
button:focus-visible,input:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.seg{display:flex;border:1px solid var(--border);border-radius:8px;overflow:hidden}.seg button{border:0;border-radius:0;background:transparent;color:var(--ink2)}
.seg button[aria-selected="true"]{background:var(--accent);color:#fff}
main{margin-top:16px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:12px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:10px 12px 6px}
.card .head{display:flex;justify-content:space-between;gap:8px;font-size:12.5px}.card .name{font-weight:600}.card .val{font-variant-numeric:tabular-nums;color:var(--ink2)}
.card .range{font-size:11px;color:var(--muted)}
svg{display:block;width:100%;height:120px}
#space{background:var(--surface);border:1px solid var(--border);border-radius:10px;position:relative}
canvas{display:block;width:100%;height:440px;touch-action:none;cursor:grab}
.hint{position:absolute;bottom:6px;inset-inline-start:12px;margin:0;font-size:11.5px;color:var(--muted)}
footer{display:flex;gap:12px;align-items:center;margin-top:14px}
input[type=range]{flex:1;accent-color:var(--accent)}
.mono{font-variant-numeric:tabular-nums;font-size:12.5px;color:var(--ink2);min-width:120px;text-align:end}
.note{min-height:1.4em;color:var(--ink2);font-size:12.5px;margin:6px 0 0}
.made{color:var(--muted);font-size:11.5px;margin-top:18px}
.empty{color:var(--muted);padding:30px;text-align:center}
@media (max-width:520px){.grid{grid-template-columns:1fr}canvas{height:320px}.mono{min-width:80px}}
"#;

const JS: &str = r#"
(function(){
var R=JSON.parse(document.getElementById('rec').textContent),W=JSON.parse(document.getElementById('words').textContent);
var rtl=document.documentElement.dir==='rtl',n=R.t.length,at=n?n-1:0,playing=false,last=0,mode='chart';
var root=document.documentElement;
function css(v){return getComputedStyle(root).getPropertyValue(v).trim();}
function fmt(v){if(v==null||!isFinite(v))return '—';var a=Math.abs(v);if(a!==0&&(a<0.01||a>=1e5))return v.toExponential(2);return (Math.round(v*1e4)/1e4).toString();}
function clock(s){var tenths=Math.round(Math.max(0,s)*10),m=Math.floor(tenths/600),rem=((tenths%600)/10).toFixed(1);return (m?m+':'+(rem.length<4?'0':''):'')+rem+' s';}
function ext(a){var lo=Infinity,hi=-Infinity;for(var i=0;i<a.length;i++){var v=a[i];if(v!=null&&isFinite(v)){if(v<lo)lo=v;if(v>hi)hi=v;}}if(lo===Infinity){lo=0;hi=1;}if(hi===lo){hi=lo+1;}return [lo,hi];}
var names=R.names.slice(0,12),chart=document.getElementById('chart'),cards=[];
var NS='http://www.w3.org/2000/svg';
function el(t,a){var e=document.createElementNS(NS,t);for(var k in a)e.setAttribute(k,a[k]);return e;}
function X(i,w){var f=n>1?i/(n-1):0.5;return rtl?w-f*w:f*w;}
if(!names.length||!n){chart.innerHTML='<p class="empty"></p>';chart.firstChild.textContent=W.nodata;}
names.forEach(function(name,si){
  var c=document.createElement('div');c.className='card';
  var h=document.createElement('div');h.className='head';
  var nm=document.createElement('span');nm.className='name';nm.textContent=name;var vl=document.createElement('span');vl.className='val';
  h.appendChild(nm);h.appendChild(vl);c.appendChild(h);
  var svg=el('svg',{viewBox:'0 0 300 120'});c.appendChild(svg);
  var rg=document.createElement('div');rg.className='range';c.appendChild(rg);chart.appendChild(c);
  var s=R.series[si],e=ext(s);rg.textContent=fmt(e[0])+' … '+fmt(e[1]);
  cards.push({svg:svg,val:vl,s:s,e:e,si:si});
});
function segPath(s,from,to,w,Y){
  var d='',open=false;
  for(var i=from;i<=to;i++){
    var v=s[i];
    if(v==null||!isFinite(v)){open=false;continue;}
    d+=(open?'L':'M')+X(i,w).toFixed(1)+','+Y(v).toFixed(1)+' ';
    open=true;
  }
  return d;
}
function drawChart(){
  cards.forEach(function(c){
    var svg=c.svg;while(svg.firstChild)svg.removeChild(svg.firstChild);
    var w=Math.max(120,Math.round(svg.clientWidth||300)),h=120;
    svg.setAttribute('viewBox','0 0 '+w+' '+h);
    var col=css('--s'+(c.si%12)),grid=css('--grid');
    for(var g=0;g<=2;g++)svg.appendChild(el('line',{x1:0,x2:w,y1:10+g*50,y2:10+g*50,stroke:grid,'stroke-width':1}));
    function Y(v){return 110-(v-c.e[0])/(c.e[1]-c.e[0])*100;}
    var fut=segPath(c.s,at,n-1,w,Y),past=segPath(c.s,0,at,w,Y);
    if(fut)svg.appendChild(el('path',{d:fut,fill:'none',stroke:col,'stroke-opacity':0.28,'stroke-width':1.6}));
    if(past)svg.appendChild(el('path',{d:past,fill:'none',stroke:col,'stroke-width':2}));
    var x=X(at,w);svg.appendChild(el('line',{x1:x,x2:x,y1:0,y2:h,stroke:css('--lit'),'stroke-width':1.4}));
    var v=c.s[at];if(v!=null&&isFinite(v)){svg.appendChild(el('circle',{cx:x,cy:Y(v),r:3.5,fill:css('--lit')}));}
    c.val.textContent=fmt(v);
  });
}
// 3-D ribbons: x time, y value (each on its own range), z series. Orbit by dragging.
var cv=document.getElementById('cv'),ctx=cv.getContext('2d'),yaw=-0.6,pitch=0.35,zoom=1,drag=null;
function drawSpace(){
  var dpr=window.devicePixelRatio||1,w=cv.clientWidth,h=cv.clientHeight;if(!w)return;
  cv.width=w*dpr;cv.height=h*dpr;ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
  var cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch),S=Math.min(w,h)*0.42*zoom;
  function P(x,y,z){var x1=x*cy-z*sy,z1=x*sy+z*cy;var y1=y*cp-z1*sp,z2=y*sp+z1*cp;var d=3.2/(3.2+z2);return [w/2+x1*S*d*(rtl?-1:1),h/2-y1*S*d,z2];}
  ctx.lineWidth=1;ctx.strokeStyle=css('--grid');
  for(var g=-4;g<=4;g++){var a=P(g/4,-0.6,-0.6),b=P(g/4,-0.6,0.6);ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.stroke();var c=P(-1,-0.6,g*0.15),d=P(1,-0.6,g*0.15);ctx.beginPath();ctx.moveTo(c[0],c[1]);ctx.lineTo(d[0],d[1]);ctx.stroke();}
  var k=names.length,stride=Math.max(1,Math.ceil(n/400));
  names.forEach(function(name,si){
    var s=R.series[si],e=ext(s),z=k>1?-0.5+si/(k-1):0,col=css('--s'+(si%12));
    function pt(i){var f=n>1?i/(n-1):0.5;return P(-1+2*f,-0.6+1.2*(s[i]-e[0])/(e[1]-e[0]),z);}
    for(var pass=0;pass<2;pass++){
      ctx.beginPath();var on=false;
      for(var i=0;i<n;i+=stride){if(s[i]==null){on=false;continue;}if(pass===0&&i>at)break;if(pass===1&&i<at)continue;var p=pt(i);if(!on){ctx.moveTo(p[0],p[1]);on=true;}else ctx.lineTo(p[0],p[1]);}
      ctx.strokeStyle=col;ctx.globalAlpha=pass===0?1:0.25;ctx.lineWidth=pass===0?2.4:1.4;ctx.stroke();
    }
    ctx.globalAlpha=1;
    if(s[at]!=null){var q=pt(at);ctx.fillStyle=css('--lit');ctx.beginPath();ctx.arc(q[0],q[1],5,0,7);ctx.fill();ctx.fillStyle=css('--ink');ctx.font='12px system-ui,sans-serif';ctx.textAlign=rtl?'right':'left';ctx.fillText(name+' '+fmt(s[at]),q[0]+(rtl?-9:9),q[1]-8);}
  });
}
cv.addEventListener('pointerdown',function(e){drag=[e.clientX,e.clientY,yaw,pitch];cv.setPointerCapture(e.pointerId);});
cv.addEventListener('pointermove',function(e){if(!drag)return;yaw=drag[2]+(e.clientX-drag[0])*0.01;pitch=Math.max(-1.4,Math.min(1.4,drag[3]+(e.clientY-drag[1])*0.01));drawSpace();});
cv.addEventListener('pointerup',function(){drag=null;});
cv.addEventListener('wheel',function(e){e.preventDefault();zoom=Math.max(0.4,Math.min(3,zoom*Math.exp(-e.deltaY*0.001)));drawSpace();},{passive:false});
document.getElementById('hint').textContent=W.drag;
var seek=document.getElementById('seek'),play=document.getElementById('play'),atEl=document.getElementById('at'),note=document.getElementById('note');
seek.max=Math.max(0,n-1);if(rtl)seek.style.direction='rtl';
function show(){seek.value=at;atEl.textContent=n?(W.frame+' '+(at+1)+' / '+n+' · '+clock(R.t[at]||0)):'';note.textContent=n?(R.note[at]||''):'';if(mode==='chart')drawChart();else drawSpace();play.textContent=playing?W.pause:W.play;}
seek.addEventListener('input',function(){at=+seek.value;playing=false;show();});
play.addEventListener('click',function(){if(!n)return;if(!playing&&at>=n-1)at=0;playing=!playing;last=0;show();if(playing)requestAnimationFrame(tick);});
function tick(ts){if(!playing)return;if(!last)last=ts;var dt=ts-last;var per=Math.max(16,Math.min(120,8000/Math.max(n,1)));if(dt>=per){at=Math.min(n-1,at+Math.max(1,Math.floor(dt/per)));last=ts;if(at>=n-1)playing=false;show();}requestAnimationFrame(tick);}
document.addEventListener('keydown',function(e){if(e.target.tagName==='INPUT'&&e.key!==' ')return;var f=rtl?-1:1;if(e.key===' '){e.preventDefault();play.click();}else if(e.key==='ArrowRight'){at=Math.max(0,Math.min(n-1,at+f));playing=false;show();}else if(e.key==='ArrowLeft'){at=Math.max(0,Math.min(n-1,at-f));playing=false;show();}else if(e.key==='Home'){at=0;show();}else if(e.key==='End'){at=Math.max(0,n-1);show();}});
function tab(m){mode=m;document.getElementById('chart').hidden=m!=='chart';document.getElementById('space').hidden=m!=='space';document.getElementById('tab-chart').setAttribute('aria-selected',m==='chart');document.getElementById('tab-space').setAttribute('aria-selected',m==='space');show();}
document.getElementById('tab-chart').onclick=function(){tab('chart');};document.getElementById('tab-space').onclick=function(){tab('space');};
var th=document.getElementById('theme');
function dark(){var t=root.getAttribute('data-theme');return t?t==='dark':window.matchMedia('(prefers-color-scheme: dark)').matches;}
function label(){th.textContent=dark()?W.light:W.dark;}
th.onclick=function(){root.setAttribute('data-theme',dark()?'light':'dark');label();show();};
var q=location.hash.match(/theme=(light|dark)/);if(q)root.setAttribute('data-theme',q[1]);
var v=location.hash.match(/view=(chart|space)/);
window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change',function(){label();show();});
window.addEventListener('resize',show);
label();tab(v?v[1]:'chart');
})();
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recordings::Frame;

    fn rec() -> Recording {
        let mut r = Recording::new("Train", "tiny </script> run", "m");
        for i in 0..20 {
            r.frames.push(Frame { t: i as f64 * 0.5, step: i, fraction: i as f32 / 20.0, note: format!("step {i}"), values: vec![("loss".into(), 2.0 - i as f64 * 0.05), ("lr".into(), 1e-4)] });
        }
        r
    }

    #[test]
    fn page_is_self_contained() {
        let h = html(&rec());
        assert!(h.starts_with("<!doctype html>"));
        assert!(!h.contains("src=\"http") && !h.contains("https://"), "no external resources");
        assert!(!h.contains("<script src") && !h.contains("<link "));
        // The title's `</script>` cannot close the data block.
        assert!(h.contains("tiny \\u003c/script\\u003e run") && h.contains("tiny &lt;/script&gt; run"));
        let d = data(&rec());
        assert_eq!(d.get("names").and_then(Json::as_array).map(|a| a.len()), Some(2));
        assert_eq!(d.get("t").and_then(Json::as_array).map(|a| a.len()), Some(20));
        assert!(h.contains("prefers-color-scheme:dark") && h.contains("data-theme"));
    }
}
