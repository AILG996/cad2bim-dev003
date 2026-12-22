import * as T from "three";
import {OrbitControls} from "three/addons/controls/OrbitControls.js";
const el=k=>document.getElementById(k);
const {report:r,codex,answer}=JSON.parse(el("data").textContent);
const pct=x=>x===null?'—':(100*x).toFixed(1)+'%';
const stages=[['整楼',-2,13],['首层',-.8,3.9],['二层',3.9,7.2],['三层',7.2,10.5],['屋面',10.5,13]];
let level=0,category='',low=false,selection=null,plan=false;
const rows=el('rows');
function bar(n,cls){return '<div class="meter '+cls+'"><span><em style="width:'+(100*n)+'%"></em></span><b>'+pct(n)+'</b></div>'}
for(const [k,stat] of Object.entries(r.stats)){
 const tr=document.createElement('tr');tr.dataset.cat=k;
 tr.innerHTML='<td><button>'+stat.name+'</button></td><td>'+stat.predicted+'</td><td>'+stat.answer+'</td><td>'+bar(stat.precision,'a')+'</td><td>'+bar(stat.coverage,'b')+'</td>';
 tr.onclick=()=>filter(k===category?'':k);rows.append(tr);
}
el('batch').textContent='本轮 P19 批次 '+r.run_id+' · 模型 SHA-256 '+r.model_sha256+' · 标准答案 SHA-256 '+r.answer_sha256;
el('batch').style.overflowWrap='anywhere';
function explain(){
 const box=el('info');box.replaceChildren();const title=el('verdict');
 function p(s){let node=document.createElement('p');node.textContent=s;box.append(node)}
 if(selection){
  const {data:d,side}=selection;
  title.textContent=(side?'标准答案 ':'Codex ')+d.id;
  p(r.stats[d.cat].name+' · '+d.kind+' · '+(d.name||d.parent||'独立构件'));
  p('标高 '+selection.min.toFixed(3)+' 至 '+selection.max.toFixed(3)+' m');
  p((side?'答案覆盖率 ':'预测贴合率 ')+pct(d.ratio)+' · 本项采样 '+d.samples+' 点');
  if(d.guid)p('IFC GlobalId '+d.guid);
  return
 }
 if(category){
  const st=r.stats[category];
  title.textContent=st.name+' · '+(st.predicted?'答案覆盖 '+pct(st.coverage):'P19 尚无几何');
  p('Codex '+st.predicted+' 项，标准答案 '+st.answer+' 项。');
  if(st.predicted){
   const first=codex.filter(d=>d.cat===category).sort((a,b)=>a.ratio-b.ratio).slice(0,3);
   p('优先复核以下构件，点击编号定位。');
   const flex=document.createElement('div');flex.className='flex';box.append(flex);
   first.forEach(d=>{let b=document.createElement('button');b.className='smallBtn';b.textContent=d.id+' · '+pct(d.ratio);b.onclick=()=>{const x=parts.find(v=>v.data===d);if(!x)return;setLevel(0);pick(x);target(x)};flex.append(b)})
  }else p('右侧显示标准答案中的结构。左侧保留空缺，未补入上游独立样例。')
 }else{
  title.textContent='主体结构未并入合并模型';
  p('P19 仅包含二层围护及跨层楼梯、栏杆。整楼墙面覆盖 '+pct(r.stats.wall.coverage)+'，首层和三层围护缺失。');
  p('梁、柱、板、基础及屋面尚未合并。P20 内部清单缺 '+r.internal_missing+' 项，不能当作与标准答案的数量差。');
  p('点击表格类别可单独检查，选“二层”查看围护。')
 }
}
const stage=el('stage'),parts=[],scenes=[],planes=[new T.Plane(new T.Vector3(0,1,0),2),new T.Plane(new T.Vector3(0,-1,0),13)];
const camera=new T.OrthographicCamera(-16,16,12,-12,.1,200);
let renderer,controls,w,h;
function filter(k){if(plan){plan=false;home(false)}category=k;selection=null;update()}
function setLevel(i){plan=false;level=i;selection=null;update();home(false)}
function target(o){
 const c=o.box.getCenter(new T.Vector3()),delta=c.clone().sub(controls.target);
 camera.position.add(delta);controls.target.copy(c);camera.zoom=1.6;camera.updateProjectionMatrix();controls.update();render()
}
function pick(o){selection=o;update()}
function render(){
 if(!renderer)return;
 renderer.setScissorTest(true);
 for(const [i,scene] of scenes.entries()){
  renderer.setScissor(i*w,0,w,h);renderer.setViewport(i*w,0,w,h);
  renderer.render(scene,camera)
 }
}
function update(){
 const [floor,lo,hi]=stages[level];
 planes[0].constant=-lo;planes[1].constant=plan?lo+1.35:hi;
 el('wallplan').classList.toggle('on',plan);
 if(controls)controls.enableRotate=!plan;
 for(const b of el('levels').children)b.classList.toggle('on',b.textContent===floor);
 for(const tr of rows.children)tr.classList.toggle('active',tr.dataset.cat===category);
 el('all').classList.toggle('on',!category);el('diff').classList.toggle('on',low);
 const count=[0,0],bad=[0,0];
 parts.forEach(o=>{
  let show=(!category||o.data.cat===category)&&o.max>(plan?lo+1.35:lo)+.00001&&o.min<planes[1].constant-.00001;
  o.obj.visible=show&&!plan;
  if(o.section){o.section.visible=plan&&show;o.section.material.color.set(o===selection?0xffffaa:low&&o.data.ratio<.5?0xff6354:o.color)}
  if(!show)return;
  count[o.side]++;
  const fail=o.data.ratio<.5;
  if(fail)bad[o.side]++;
  o.obj.material.color.set(o===selection?0xfff49a:low&&fail?0xff6354:o.color);
  o.obj.material.opacity=low&&!fail&&o!==selection?.13:1;
  o.obj.material.transparent=o.obj.material.opacity<1;o.obj.material.depthWrite=!o.obj.material.transparent;
  if(o.obj.children[0])o.obj.children[0].visible=!low||fail||o===selection
 });
 el('view').textContent=(plan?'二层墙体 · +5.250 m 剖切':floor)+' · '+(category?r.stats[category].name:'全部类别');
 el('warn').textContent=low?'红色表示该项的全高近距比例低于 50%，仅用于排查。':'';
 for(let i=0;i<2;i++)el(i?'lb':'la').textContent=count[i]?'当前可见 '+count[i]+' 项'+(low?' · 低匹配 '+bad[i]+' 项':'')+(i?'　标准答案':'　Codex 复跑'):'该范围没有对应几何';
 explain();render()
}
function home(top){
 if(!renderer)return;
 const y=level===0?5.2:(stages[level][1]+stages[level][2])/2;
 controls.target.set(0,y,0);camera.position.set(top?0:-36,top?y+55:y+31,top?.001:39);
 camera.zoom=1;camera.updateProjectionMatrix();controls.update();render()
}
function size(){
 w=Math.floor(stage.clientWidth/2);h=stage.clientHeight;
 renderer.setSize(w*2,h,false);
 let unit=Math.max(27/w,25/h);
 camera.left=-w*unit/2;camera.right=-camera.left;camera.top=h*unit/2;camera.bottom=-camera.top;
 camera.updateProjectionMatrix();render()
}
function sectionAt(geo,y,color){
 const p=geo.attributes.position,index=geo.index,segments=[];
 for(let i=0;i<index.count;i+=3){
  const hits=[];
  for(let e=0;e<3;e++){
   const a=index.getX(i+e),b=index.getX(i+(e+1)%3),h=p.getY(a),g=p.getY(b);
   if((h>y)===(g>y))continue;
   const k=(y-h)/(g-h);
   hits.push(p.getX(a)+(p.getX(b)-p.getX(a))*k,y+.001,p.getZ(a)+(p.getZ(b)-p.getZ(a))*k)
  }
  if(hits.length===6)segments.push(...hits)
 }
 const shape=new T.BufferGeometry();shape.setAttribute("position",new T.Float32BufferAttribute(segments,3));
 return new T.LineSegments(shape,new T.LineBasicMaterial({color,depthTest:false}))
}
function create(items,side){
 const scene=new T.Scene();scenes.push(scene);
 const light=new T.DirectionalLight(0xffffff,2.06);light.position.set(-13,19,10);scene.add(light,new T.HemisphereLight(0xffffff,0x71839a,1.76));
 const grid=new T.GridHelper(54,54,0x4c7081,0x34536b);grid.position.y=-1.48;grid.material.transparent=true;grid.material.opacity=.36;scene.add(grid);
 const colors=side?{wall:0xe9b27f,column:0xb88057,window:0x9a6542,door:0xe5904c,slab:0xc6956b,beam:0xa66e4d,stair:0xffce8b,rail:0xffb27d}:{wall:0x70d5c8,door:0x199580,window:0x42aaaa,stair:0xa7f1ea,rail:0x51ffe0};
 for(const d of items){
  const geo=new T.BufferGeometry(),xyz=[];
  for(let j=0;j<d.v.length;j+=3)xyz.push(d.v[j]-5.905,d.v[j+2],8.8-d.v[j+1]);
  geo.setAttribute('position',new T.Float32BufferAttribute(xyz,3));geo.computeBoundingBox();
  const color=colors[d.cat],opt={color,clippingPlanes:planes};
  let obj;
  if(d.f.length){
   geo.setIndex(d.f);geo.computeVertexNormals();
   obj=new T.Mesh(geo,new T.MeshLambertMaterial({...opt,side:T.DoubleSide,flatShading:true,polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1}));
   obj.add(new T.LineSegments(new T.EdgesGeometry(geo,30),new T.LineBasicMaterial({color:side?0x543721:0x123840,clippingPlanes:planes,transparent:true,opacity:.43,depthWrite:false})))
  }else obj=new T.Line(geo,new T.LineBasicMaterial(opt));
  const box=geo.boundingBox;
  const item={side,data:d,obj,box,color,min:box.min.y,max:box.max.y};
  if(d.cat==='wall'){
   item.section=sectionAt(geo,5.25,color);item.section.renderOrder=4;item.section.visible=false;
   item.section.userData.item=item;scene.add(item.section)
  }
  obj.userData.item=item;parts.push(item);scene.add(obj)
 }
}
el('all').onclick=()=>filter('');
[...el('levels').children].forEach((b,i)=>b.onclick=()=>setLevel(i));
el('top').onclick=()=>home(true);
el('wallplan').onclick=()=>{plan=!plan;level=2;category='wall';selection=null;update();home(plan)};
el('reset').onclick=()=>{category='';low=false;setLevel(0)};
el('diff').onclick=()=>{low=!low;selection=null;update()};
explain();
try{renderer=new T.WebGLRenderer({antialias:true,alpha:true})}catch{el('fault').hidden=false}
if(renderer){
 renderer.localClippingEnabled=true;renderer.setPixelRatio(Math.min(2,devicePixelRatio));
 const canvas=renderer.domElement;stage.prepend(canvas);
 controls=new OrbitControls(camera,canvas);controls.minZoom=.55;controls.maxZoom=12;controls.maxPolarAngle=Math.PI*.65;
 create(codex,0);create(answer,1);size();home(false);update();
 controls.addEventListener('change',render);addEventListener('resize',size);
 const ray=new T.Raycaster();ray.params.Line.threshold=.095;let start;
 canvas.onpointerdown=e=>{start=[e.clientX,e.clientY]};
 canvas.onpointerup=e=>{
  if(!start||Math.hypot(start[0]-e.clientX,start[1]-e.clientY)>4)return;
  const rect=canvas.getBoundingClientRect(),x=(e.clientX-rect.left)/rect.width*2,side=Math.floor(x);
  ray.setFromCamera(new T.Vector2(2*(x-side)-1,1-2*(e.clientY-rect.top)/rect.height),camera);
  const hits=ray.intersectObjects(parts.filter(o=>o.side===side&&(plan?o.section?.visible:o.obj.visible)).map(o=>plan?o.section:o.obj),false);
  const hit=hits.find(k=>planes.every(p=>p.distanceToPoint(k.point)>=-.0011));
  pick(hit?.object.userData.item||null)
 };
 document.body.dataset.ready='1'
}