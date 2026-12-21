// P03 沿用 P02 的图纸导航和等比例世界坐标变换。此处只读取毫米端点，不在浏览器内再次换算。
const demo=!!report.demo;
const style=document.createElement("style");
style.textContent=[
 ".right .panel{padding:14px 16px}.right .section-title{margin-bottom:9px}",
 ".measure{color:#006f63;background:#eaf7f3;border:1px solid #d3ece5;border-radius:8px;margin:9px 0;padding:10px 12px}",
 ".measure b{font:600 29px var(--mono);overflow-wrap:anywhere}.measure span{font-size:13px}.measure small{display:block;color:#47736c}",
 ".coord{display:grid;grid-template-columns:32px minmax(0,1fr) minmax(0,1fr);font:12px/1.8 var(--mono);text-align:right;background:#f5f8fb;border-radius:6px;padding:6px 9px;column-gap:5px}",
 ".coord span:nth-child(3n+1){text-align:left;color:#506778}.coord span{overflow-wrap:anywhere}.coord small{font-family:'Microsoft YaHei';font-size:11px}",
 ".reason,.audit{display:block;font-size:12px;line-height:1.65;padding:9px 10px;margin-top:9px;border-radius:6px;background:#eef5f7;color:#365468}",
 ".audit{width:100%;text-align:left;white-space:normal;border:1px solid #dbe6ec}.audit.caution{background:#fff4df;border-color:#ffe5b6;color:#87530e}",
 ".audit strong{display:block;margin-bottom:3px}.right .kv{margin-top:5px}.right h3 small{float:right;font-weight:400}",
 "#scale{position:absolute;right:71px;bottom:44px;padding:7px 12px 9px;pointer-events:none;min-width:86px;text-align:center;font:12px var(--mono)}",
 "#tick{display:block;margin:4px auto 0;height:6px;border:solid #e5f3fa;border-width:0 2px 2px;box-sizing:border-box}",
 "#rulerNote{position:absolute;left:50%;transform:translateX(-50%);top:64px;padding:9px 13px;text-align:center;pointer-events:none;font-size:13px;max-width:90%;width:max-content;color:#8df1df}",
 "#ruler[aria-pressed=true]{background:#007867;border-color:#5ed5c7}.sampleLink{font-size:13px;font-weight:bold}",
 ".tools #file{font-size:12px}#thumb{margin-left:auto}#unitBtn{font-size:13px}#detail .big{font-size:20px}",
 "@media(max-width:1190px){#sourceInfo{display:none}.tools #file{display:none}.tools .push{margin:0}#unitBtn{margin-left:auto}}",
 "@media(max-width:610px){#scale{right:64px;padding-inline:6px}.tools button{padding:6px}#unitBtn{margin-left:0}.sampleLink{margin-left:auto}}"
].join("\n");
if(demo)style.textContent+="#navbox,.tabbar button[data-i='0'],.tabbar button[data-i='1'],.tabbar button[data-i='3'],.tabbar button[data-i='4'],.tabbar button[data-i='5'],.tabbar button[data-i='6'],.tabbar button[data-i='10']{display:none}";
document.head.append(style);
document.querySelector("h1").textContent=demo?"等长与缩放自测":"单位与量距工具";
document.title=document.querySelector("h1").textContent+" · P03";
document.querySelector(".tag").textContent="P03";
$("metaBtn").insertAdjacentHTML("beforebegin",
 '<a class="sampleLink" href="'+(demo?'../index.html':'demo/index.html')+'">'+(demo?'返回图纸':'等长自测 ↗')+'</a><button id="unitBtn">单位依据</button>');
$("grid").insertAdjacentHTML("beforebegin",'<button id="ruler" aria-pressed="false">两点量距</button>');
$("stage").insertAdjacentHTML("beforeend",'<div class="glass" id="scale"><span id="scaleValue"></span><i id="tick"></i></div><div class="glass" id="rulerNote" hidden></div>');
tabs.push("单位判断","已知轴距","长度统计");
if(demo){
 // 比较正方形的四条边时保持同一视窗，小斜线另行放大。
 $("list").onclick=e=>{
  const button=e.target.closest("button");
  if(!button)return;
  const line=filtered[+button.dataset.index];
  select(line,line.handle==="A5"?"detail":"fit");
 };
}
listen("unitBtn",()=>openTab(9));
listen("statsBtn",()=>openTab(11));
const fixed=n=>n===null?"无":Math.abs(n)>0&&Math.abs(n)<.001?n.toExponential(3):Number(n.toFixed(3)).toString();
const lengthText=n=>n>0&&n<.001?fixed(n):n.toFixed(3);
const axisText=a=>a.axis_checks.length?a.axis_checks.length+" 段轴距通过核对":"轴距待复核";
function measureTable(i){
 const ds=report.drawings;
 if(i===9){
   if(demo)return [["测试项目","输入","结果"],report.demo];
   return [["题号","图纸","文件头","题规","倍率","依据与告警","条款原文"],
      ds.map(d=>{
       const a=d.audit,s=a.instruction;
       return [d.case_id,names[d.discipline],"$INSUNITS="+a.insunits,s.unit+" · 第 "+s.source_line+" 行","×"+a.factor_to_mm,
       [a.warnings.join(" ")||"题规和文件头一致",axisText(a)].join(" · "),s.raw_text];
      })];
 }
 if(i===10)return [["题号","图纸","轴对","方向","原始坐标","题规 mm","实测 mm","误差 mm","判定"],
   ds.flatMap(d=>d.audit.axis_checks.map(c=>[d.case_id,names[d.discipline],c.pair,c.direction,c.raw_coords.map(fixed).join(" → "),
     c.expected_mm,fixed(c.measured_mm),fixed(c.error_mm),"通过 · ±"+d.audit.axis_tolerance_mm+" mm"]))];
 const fields=["count","excluded","min_mm","p05_mm","p25_mm","p50_mm","p75_mm","p95_mm","max_mm"];
 return [["题号","图纸","有效条数","隔离及纯竖向","最短 mm","P05","P25","中位数","P75","P95","最长 mm"],
  ds.map(d=>[d.case_id,names[d.discipline],...fields.map(key=>fixed(d.stats[key]))])];
}
function drawingChanged(){
 const a=info.audit;
 clearMeasure(false);
 $("units").textContent=demo?"合成坐标 · mm":"$INSUNITS = "+a.insunits+"　·　"+(a.insunits===0?"按题规 ":"")+a.instruction.unit+" × "+a.factor_to_mm+" → mm";
 $("units").className="push "+(a.warnings.length?"bad":"good");
 const el=$("summary");
 const controls=el.querySelector(".summaryGrid");
 el.replaceChildren(controls);
 el.insertAdjacentHTML("beforeend",kv("有效平面线",num(info.stats.count))+kv("长度中位数",fixed(info.stats.p50_mm)+" mm")+
  '<p class="tip">只统计有效平面线。隔离线和纯竖向线可单独查看。</p>');
 if(demo){
   $("case").hidden=true;document.querySelector(".segment").hidden=true;
   $("file").textContent="同一视窗 · 毫米";
   $("sourceInfo").textContent="合成自测";
   $("status").textContent="●　合成自测";
   $("unitBtn").textContent="自测记录";
   $("metaBtn").hidden=true;
 }
}
function measureDetail(){
 clearMeasure(false);
 const l=selection, el=$("detail"), a=info.audit;
 if(!l){el.innerHTML='<p class="muted">请选择一条直线</p>';return}
 const [rawA,rawB,dx,dy,dz,length,spatial,angle,unitName,factor]=l.metrics;
 const src=unitName||a.instruction.unit;
 const degrees=angle===null?"无平面方向":fixed(angle*180/Math.PI)+"°  /  "+fixed(angle)+" rad";
 const coords=(label,p,q)=>p.map((v,i)=>'<span>'+label+"·"+"XYZ"[i]+'</span><span title="'+v+'">'+fixed(v)+'</span><span title="'+q[i]+'">'+fixed(q[i])+'</span>').join("");
 const valid=angle!==null;
 const scale=factor||a.factor_to_mm;
 const example=demo?"上边原长 1 米，下边原长 1000 毫米。点「全图」看正方形，缩放后四边应始终等长。":null;
 const basis=demo?"查看换算与拦截记录":a.insunits===0?"单位码 0 未指定，按题规第 "+a.instruction.source_line+" 行":"文件头与题规第 "+a.instruction.source_line+" 行一致";
 const check=a.axis_checks[0];
 const evidence=example||(check?axisText(a)+"，"+check.pair+" 轴为 "+fixed(check.measured_mm)+" mm":"未找到同名轴对，待复核");
 const png=!demo&&info.preview===l.handle?'<a id="thumb" href="'+info.case_id+'/'+info.discipline+'/preview/'+l.handle+'.png" target="_blank">局部图 ↗</a>':'';
 el.innerHTML='<div class="flex"><b class="big">'+esc(l.handle)+'</b><span class="badge '+(category(l)?'warn':'')+'">'+kinds[l.kind]+'</span>'+png+'</div>'+
  '<div class="measure"><small>'+(valid?"平面长度 · A 到 B":category(l)?"已隔离 · 不计入统计":"纯竖向 · 平面投影为点")+'</small><b id="length">'+lengthText(length)+'</b> <span>mm</span></div>'+
  kv("ΔX  /  ΔY",fixed(dx)+"  /  "+fixed(dy)+" mm")+kv("方向角",degrees)+
  (dz?kv("ΔZ  /  三维长度",fixed(dz)+"  /  "+fixed(spatial)+" mm"):"")+kv("图层",l.layer)+
  '<button id="basis" class="audit '+(a.warnings.length?'caution':'')+'"><strong>'+esc(basis)+' ↗</strong>'+esc(evidence)+'</button>'+
  '<h3>端点坐标 <small>原值 × '+scale+' → 毫米</small></h3>'+
  '<div class="coord"><small>点</small><small>原值（'+esc(src)+'）</small><small>毫米（mm）</small>'+coords("A",rawA,l.a)+coords("B",rawB,l.b)+'</div>'+
  '<button class="full primary" id="enlarge">'+(valid?"放大端点":"定位原图位置")+'</button>'+
  '<p class="tip">A 是起点，B 是终点。'+(valid?"角度从 X 正方向逆时针计。线长不能直接当作墙厚。":"此线没有有效平面方向。")+'</p>';
 listen("enlarge",()=>{focusLine("detail");if(innerWidth<610)$("stage").scrollIntoView({block:"center"})});
 listen("basis",()=>openTab(demo||!check?9:10));
}

let measuring=false,points=[];
function clearMeasure(active){
 measuring=active;points=[];
 $("ruler").setAttribute("aria-pressed",String(active));
 $("ruler").textContent=active?"退出量距":"两点量距";
 $("rulerNote").hidden=!active;
 $("rulerNote").textContent="点击起点 · 靠近端点自动吸附 · Esc 退出";
 requestDraw();
}
listen("ruler",()=>clearMeasure(!measuring));
document.addEventListener("keydown",e=>{if(e.key==="Escape"&&measuring)clearMeasure(false)});
function pickPoint(x,y){
 if(!measuring)return false;
 if(points.length===2)points=[];
 let point=world(x,y),distance=10,snap=false;
 for(const l of filtered){
  if(category(l))continue;
  for(const p of [l.a,l.b]){
    const [px,py]=project(p),d=Math.hypot(px-x,py-y);
    if(d<distance){distance=d;point=p;snap=true}
  }
 }
 points.push({point,snap});
 const note=$("rulerNote");
 if(points.length===1)note.textContent=(snap?"起点已吸附":"自由起点")+" · 再点终点";
 else{
  const [a,b]=points.map(p=>p.point);
  const dx=b[0]-a[0],dy=b[1]-a[1];
  note.textContent=(points.every(p=>p.snap)?"两端已吸附":"含自由点 · 约")+" "+lengthText(Math.hypot(dx,dy))+" mm　ΔX "+fixed(dx)+"　ΔY "+fixed(dy)+"　· 点击重测";
 }
 requestDraw();
 return true;
}
function measureOverlay(g){
 if(demo&&!measuring&&selection?.handle==="A1"&&filtered.length===lines.length){
   const bottom=lines.find(l=>l.handle==="A2");
   const a=project(bottom.a),b=project(bottom.b);
   if(a[1]<H-36&&a[1]>100)label(g,"1000 mm",(a[0]+b[0])/2,a[1]-20,"#b4e7fa");
 }
 const maxWidth=W<420?60:112;
 const base=10**Math.floor(Math.log10(maxWidth/unit));
 const span=[5,2,1].find(k=>k*base*unit<=maxWidth+.000001)*base;
 $("scaleValue").textContent=Number(span.toPrecision(5))+" mm";
 $("tick").style.width=(span*unit)+"px";
 if(measuring){
   const dots=points.map(p=>project(p.point));
   if(dots.length===2){
     g.setLineDash([6,4]);stroke(g,...dots[0],...dots[1],"#65ffdf",3);g.setLineDash([]);
   }
   for(const [x,y] of dots){circle(g,x,y,6,"#0c3343","#65ffdf",2)}
 }else if(selection?.metrics[7]!=null){
   const a=project(selection.a),b=project(selection.b);
   const x=(a[0]+b[0])/2,y=(a[1]+b[1])/2;
   const large=Math.hypot(a[0]-b[0],a[1]-b[1])>60;
   const txt=(demo&&selection.handle==="A1"?"1 m = ":"")+lengthText(selection.metrics[5])+" mm";
   g.font="bold 13px Consolas,monospace";
   const width=g.measureText(txt).width+18;
   const tx=x+(Math.abs(a[1]-b[1])>Math.abs(a[0]-b[0])&&large?width/2+24:0),ty=y+(large?-32:37);
   if(tx>width/2&&tx<W-width/2&&ty>65&&ty<H-40){
     g.fillStyle="#402f19";g.beginPath();g.roundRect(tx-width/2,ty-12,width,24,5);g.fill();
     label(g,txt,tx,ty,"#ffcf85");
   }
 }
}
extension={fitHeight:()=>demo?Math.max(.4,1-220/H):.78,contextRatio:2.6,drawing:drawingChanged,detail:measureDetail,table:measureTable,pick:pickPoint,overlay:measureOverlay};
