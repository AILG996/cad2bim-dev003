import * as T from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';

const $=s=>document.querySelector(s), el=id=>document.getElementById(id);
const icons={
 plan:'M3 3h18v18H3z M3 12h7v9m0-9V8m5-5v7h6m-6 6h6',
 cube:'M12 2 3 7v10l9 5 9-5V7z M3 7l9 5 9-5m-9 5v10',
 layers:'m12 3 10 5-10 5L2 8z M2 12l10 5 10-5M2 16l10 5 10-5',
 camera:'M4 7h3l1.5-3h7L17 7h3a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V9a2 2 0 0 1 2-2ZM16 13a4 4 0 1 1-8 0 4 4 0 0 1 8 0',
 full:'M4 9V4h5m6 0h5v5m0 6v5h-5M9 20H4v-5',fit:'M8 3H3v5m0 8v5h5m8 0h5v-5m0-8V3h-5M7 7h10v10H7z',
 eye:'M2 12Q12-2 22 12 12 26 2 12ZM15 12a3 3 0 1 1-6 0 3 3 0 0 1 6 0',
 off:'m3 3 18 18M9 6q7-2 13 6l-3 4M6 7l-4 5q6 9 14 5',
 ghost:'M12 2 3 7v10l9 5 9-5V7z M3 7l9 5 9-5m-9 5v10 M12 2v3m0 3v1M3 17l3-1.7m12 0 3 1.7',
 orbit:'M5 17Q0 14 3 10q3-4 10-4t9 6q0 5-11 6m4-4-4 4 4 4M12 9v4',
 plus:'M5 12h14m-7-7v14',minus:'M5 12h14',close:'m6 6 12 12M6 18 18 6',
 play:'M7 4 20 12 7 20Z',pause:'M6 5h4v14H6zM14 5h4v14h-4z',info:'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M12 11v6m0-10v.5'
};
const icon=k=>'<svg viewBox="0 0 24 24" aria-hidden="true"><path d="'+icons[k]+'"/></svg>';
document.querySelectorAll('[data-icon]').forEach(x=>{x.insertAdjacentHTML('afterbegin',icon(x.dataset.icon));if(x.title)x.setAttribute('aria-label',x.title)});
const data=JSON.parse(el('source').textContent);
const movie=location.search.includes("movie");
const stage=el('stage'),scene=new T.Scene(),cam=new T.OrthographicCamera(-20,20,20,-20,.1,230);
let renderer;
try{renderer=new T.WebGLRenderer({alpha:true,antialias:true,preserveDrawingBuffer:true})}catch(err){el('error').hidden=false;throw err}
if(movie)stage.style.top='0';
const canvas=renderer.domElement;stage.prepend(canvas);
renderer.setPixelRatio(Math.min(devicePixelRatio,2));
renderer.shadowMap.enabled=true;renderer.shadowMap.type=T.PCFSoftShadowMap;
const controls=new OrbitControls(cam,canvas);controls.enableDamping=true;controls.dampingFactor=.12;controls.minZoom=.48;controls.maxZoom=6;controls.maxPolarAngle=Math.PI*.56;controls.autoRotateSpeed=1.15;
const vec=(...p)=>new T.Vector3(...p),clamp=x=>Math.max(0,Math.min(1,x)),ease=x=>(x=clamp(x),x*x*(3-2*x)),mix=(a,b,x)=>a+(b-a)*x;
const key=new T.DirectionalLight(0xfff4dd,2.2);key.position.set(-14,31,19);key.castShadow=true;
Object.assign(key.shadow.camera,{left:-21,right:21,top:24,bottom:-22,near:1,far:82});key.shadow.mapSize.set(2048,2048);key.shadow.bias=-.00022;key.shadow.normalBias=.015;
const rim=new T.DirectionalLight(0xb2dbff,1.1);rim.position.set(19,14,-14);
scene.add(key,rim,new T.HemisphereLight(0xe8f5ff,0x8396b3,1.85));
const groups=[
 ['slab','楼板与基础','#849ab0'],['column','柱','#9ad2c8'],['beam','梁','#6993bf'],['wall','墙体','#e1e6ec'],['door','门','#dfa26d'],['window','窗与幕墙','#5dbfea'],['stair','楼梯','#b3a2dd'],['rail','栏杆','#87a5bc'],['roof','坡屋面','#598aa7']
];
const names={},colors={},enabled={},counts={},models=[],meshes=[],levels=['基础','首层','二层','三层','屋面'];
for(const [k,n,c] of groups){names[k]=n; colors[k]=c;enabled[k]=true;counts[k]=0}
enabled.cad=true;names.cad='CAD 底图';
let t=18,mode='model',floor=1,spread=0,playing=false,ghost=false,spin=false,speed=1,selected=null,layoutW=0,layoutH=0,changing=null,dirty=true;
const stages=[['CAD 读图',0],['梁板柱',5.6],['墙体',9.8],['门窗楼梯',14.3],['屋面合拢',18]];
const surface={wall:0xe1e0d8,column:0x8db5b0,slab:0x94a9bb,beam:0x7794ac,roof:0x345d78,stair:0xb1a8a5,rail:0x3c576a,window:0x347d9e,door:0xb37848};
const materials={},edges={},highlight=new T.MeshLambertMaterial({color:0x68ffdf,emissive:0x056357,side:T.DoubleSide});
for(const [k] of groups){
 const mat=new T.MeshLambertMaterial({color:surface[k],side:T.DoubleSide,flatShading:true,polygonOffset:true,polygonOffsetFactor:.8,polygonOffsetUnits:({wall:6,column:3,beam:2,slab:5,roof:1})[k]||1});
 // 用局部坐标为平整的 IFC 窗体、门板和屋面提供展示材质。
 if(['window','door','roof'].includes(k)){
 mat.onBeforeCompile=s=>{
  s.vertexShader='attribute vec3 localCoord;varying vec3 vLocal;varying vec3 vWorld;\n'+s.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\nvLocal=localCoord;vWorld=position;');
  s.fragmentShader='varying vec3 vLocal;varying vec3 vWorld;\n'+s.fragmentShader.replace('#include <color_fragment>', '#include <color_fragment>\n'+({
   roof:'float u=(vWorld.x+vWorld.z)*2.6; float f=abs(fract(u)-.5);float a=max(fwidth(u),.001);diffuseColor.rgb*=1.-.28*(1.-smoothstep(.018,.018+a,f));',
   window:'float w=vLocal.x;float h=vLocal.y;float bar=min(abs(fract(w*vLocal.z+.5)-.5)/vLocal.z, min(h,1.-h));float frame=1.-smoothstep(.015,.024,min(bar,abs(h-.76)));diffuseColor.rgb=mix(mix(vec3(.023,.12,.18),vec3(.17,.47,.6),h),vec3(.018,.043,.062),frame);',
   door:'float w=vLocal.x;float h=vLocal.y;float edge=min(min(w,1.-w),1.-h);diffuseColor.rgb*=.92+.08*sin(w*98.);if(edge<.039)diffuseColor.rgb*=.26;if(vLocal.z>1.5 && edge>.06 && h>.12)diffuseColor.rgb=mix(vec3(.034,.094,.122),vec3(.16,.37,.46),h);if(vLocal.z>1.5 && abs(fract(w*vLocal.z+.5)-.5)<.022)diffuseColor.rgb=vec3(.018,.036,.05);'
  })[k]);
 };
 mat.customProgramCacheKey=()=>k
 }
 materials[k]=mat;edges[k]=new T.LineBasicMaterial({color:k==='roof'?0x9ccce5:0x0e2738,transparent:true,opacity:k==='roof'?.48:.34,depthWrite:false})
}
const total=data.solids.length;
for(const [id,k,level,ifc,v,idx] of data.solids){
 const g=new T.BufferGeometry(),points=[];
 for(let i=0;i<v.length;i+=3)points.push(v[i]-5.905,v[i+2],8.8-v[i+1]);
 g.setAttribute('position',new T.Float32BufferAttribute(points,3));g.setIndex(idx);g.computeBoundingBox();
 const box=g.boundingBox,size=box.getSize(vec()),lo=box.min.y,hi=box.max.y;
 const local=[],isX=size.x>=size.z,width=Math.max(size.x,size.z);
 for(let i=0;i<points.length;i+=3)local.push((isX?points[i]-box.min.x:points[i+2]-box.min.z)/width,(points[i+1]-lo)/size.y,Math.max(1,Math.round(width/1.18)));
 g.setAttribute('localCoord',new T.Float32BufferAttribute(local,3));g.computeVertexNormals();
 const mesh=new T.Mesh(g,materials[k]),edge=new T.LineSegments(new T.EdgesGeometry(g,24),edges[k]);
 mesh.castShadow=true;mesh.receiveShadow=true;mesh.add(edge);scene.add(mesh);
 const phase=({slab:1.7,column:2,beam:2.3,wall:5.65,door:9.95,window:10.3,stair:10,rail:10.5,roof:14.4})[k];
 const delay=(box.min.x+7+box.min.z+11)/33*.43;
 let start=phase+Math.max(0,level-1)*(phase<4?.69:1)+delay;
 if(level===0)start=1.5;
 if(k==='slab'&&level>1)start+=.6;
 if(k==='roof')start=14.4+(Number(id.slice(-2))-1)*.24;
 const duration=k==='roof'?1.65:k==='wall'?1.5:1.12;
 const o={id,k,level,ifc,mesh,size,lo,hi,start,duration};
 mesh.userData.part=o;models.push(o);meshes.push(mesh);counts[k]++;
}
// 世界坐标网格，随镜头旋转并在远处淡出。
const scan=lines(new T.Group(),[-8,0,0,8,0,0],0x87fff1,.9);
scene.add(scan);
const gridMat=new T.ShaderMaterial({transparent:true,depthWrite:false,uniforms:{plan:{value:0}},vertexShader:'varying vec2 p;void main(){p=position.xy;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',fragmentShader:`
varying vec2 p;uniform float plan;
float grid(vec2 uv){vec2 d=abs(fract(uv-.5)-.5)/fwidth(uv);return 1.-min(min(d.x,d.y),1.);}
void main(){
 float f=(.23*grid(p)+.35*grid(p/5.))*(1.-smoothstep(10.,48.,length(p)));
 gl_FragColor=vec4(.23,.4,.53,f*(1.-plan*.18));
}`});
const grid=new T.Mesh(new T.PlaneGeometry(150,150),gridMat);grid.rotation.x=-Math.PI/2;grid.position.set(.095,-1.57,-.2);scene.add(grid);
const shadow=new T.Mesh(new T.PlaneGeometry(80,80),new T.ShadowMaterial({opacity:.35}));shadow.rotation.x=-Math.PI/2;shadow.material.depthWrite=false;grid.renderOrder=-3;shadow.renderOrder=-2;shadow.position.y=-1.52;shadow.receiveShadow=true;scene.add(shadow);
const drawings=data.plans.map((paths,i)=>{
 const a=new T.Group();scene.add(a);
 paths.forEach((v,j)=>{
  const pts=[];for(let n=0;n<v.length;n+=2)pts.push(v[n]/1000-5.905,0,8.8-v[n+1]/1000);
  const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(pts,3));
  const mat=new T.LineBasicMaterial({color:[0x7cf9ff,0x4ec5e3,0x75adcf,0x438aa4][j],transparent:true,depthWrite:false});
  a.add(new T.LineSegments(g,mat))
 });
 a.position.y=-1.48;return a;
});
const frame=new T.Group();scene.add(frame);
function lines(parent,array,color,opacity=1,dash=false){
 const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(array,3));
 const opt={color,transparent:true,opacity,depthWrite:false};
 const l=new T.LineSegments(g,dash?new T.LineDashedMaterial({...opt,dashSize:.23,gapSize:.21}):new T.LineBasicMaterial(opt));l.computeLineDistances();parent.add(l);return l
}
const guides=[];
for(const x of [-1,1])for(const z of [-1,1]){
 const a=x*7.45,b=z*10.7;
 lines(frame,[a,-1.44,b,a-x*.85,-1.44,b,a,-1.44,b,a,-1.44,b-z*.85],0x6be3df,.86);
 guides.push(lines(frame,[x*6.42,-1.45,z*9.68,x*6.42,19.8,z*9.68],0x71e9ec,.38,true));
}
const levelLabels=[1,2,3,4].map((l,i)=>{
 let d=document.createElement('div');d.className='level';d.innerHTML='<b>'+levels[l]+'</b><span>+'+['0.000','3.900','7.200','10.500'][i]+'</span>';el('labels').append(d);return d
});
const cadTime=()=>1-ease((t-1.15)/2.45);
function updateScene(){
 let count=0;
 for(const o of models){
  const {mesh,k,level,start,duration,lo}=o;
  const a=ease((t-start)/duration);
  mesh.visible=a>.001&&enabled[k]&&mode!=='plan';
  if(!mesh.visible)continue;
  count++;
  mesh.scale.y=Math.max(.001,a);
  mesh.position.y=lo*(1-a)+Math.max(0,level-1)*spread*2.62+(level>0?.56*spread:0)+(k==='roof'?(1-a)*2.4:0);
 }
 if(selected&&!selected.mesh.visible)select(null);
 for(const k of ['wall','roof','slab']){
  const m=materials[k];m.transparent=ghost;m.opacity=ghost?.18:1;m.depthWrite=!ghost;
  edges[k].opacity=ghost?.25:(k==='roof'?.48:.34)
 }
 scan.visible=t>0 && t<1.5 && enabled.cad;scan.position.set(0,-1.425,12-t*16);scan.material.opacity=Math.sin(Math.PI*clamp(t/1.5));
 const isPlan=mode==='plan';
 drawings.forEach((d,i)=>{
  d.visible=enabled.cad&&i===(isPlan?floor-1:0);
  const amount=isPlan?1:cadTime();
  d.children.forEach((l,j)=>{l.material.opacity=[.98,.93,.76,.56][j]*(.63+.37*amount);
  const n=l.geometry.attributes.position.count;
  l.geometry.setDrawRange(0,isPlan?n:2*Math.floor(n*(.18+.82*ease(t/1.45))/2))})
 });
 frame.visible=enabled.cad||spread>.1;guides.forEach(l=>l.visible=spread>.15);
 shadow.visible=!isPlan;gridMat.uniforms.plan.value=isPlan?1:0;
 el('count').textContent=isPlan?'建筑图 · '+levels[floor]:count+' / '+total+' 个构件';
 el('status').textContent=isPlan?'CAD 平面':playing?'正在转换':t>=18?'播放转换过程':t<=.01?'开始转换':'继续转换';
 el('time').textContent='00:'+String(Math.floor(t)).padStart(2,'0')+' / 00:18';
 el('scrub').value=Math.round(t*100);el('scrub').style.setProperty('--pct',t/18*100+'%');
 const step=playing? (t<1.5?0:t<5.65?1:t<9.95?2:t<14.4?3:4):stages.findLastIndex(([,time])=>t>=time-.001);
 [...el('steps').children].forEach((b,i)=>b.classList.toggle('current',i===step));
 dirty=true
}
const press=(id,val)=>el(id).setAttribute('aria-pressed',String(val));
const axes=['X','Y','Z'].map((label,i)=>[label,['#f38e83','#73d4bb','#80bafa'][i],[vec(1,0,0),vec(0,0,-1),vec(0,1,0)][i]]);
function hud(){
 const inv=cam.quaternion.clone().invert();
 let txt='';
 for(const [label,color,v] of axes.map(([l,c,n])=>[l,c,n.clone().applyQuaternion(inv)]).sort((a,b)=>a[2].z-b[2].z)){
  let x=36+v.x*29,y=36-v.y*29;
  txt+='<g stroke="'+color+'"><line x1="36" y1="36" x2="'+x+'" y2="'+y+'"/><circle cx="'+x+'" cy="'+y+'" r="8" fill="#142435"/><text x="'+x+'" y="'+(y+3.5)+'" fill="'+color+'" text-anchor="middle" font-size="10" stroke="none">'+label+'</text></g>'
 }
 el('axes').innerHTML='<svg viewBox="0 0 72 72">'+txt+'<circle cx="36" cy="36" r="3.5" fill="#d7ecff" stroke="none"/></svg>';
 levelLabels.forEach((label,i)=>{
 const y=[0,3.9,7.2,10.5][i]+spread*(.56+i*2.62);
 const right=vec(1,0,0).applyQuaternion(cam.quaternion);
 const p=vec(0,y,0).addScaledVector(right,6.44*Math.abs(right.x)+9.7*Math.abs(right.z)).project(cam);
 const x=(1+p.x)*layoutW/2+4,top=(1-p.y)*layoutH/2;
 label.hidden=spread<.93||x>layoutW-(layoutW<660?62:125)||top<8||top>layoutH-115;
 label.style.left=x+'px';label.style.top=top+'px';
 });
}
function resize(){
 layoutW=stage.clientWidth;layoutH=stage.clientHeight;
 renderer.setSize(layoutW,layoutH,false);projection();dirty=true
}
function projection(){
 const w=layoutW,h=layoutH,small=w<=850||innerHeight<=655;
 const bottom=movie?102:innerHeight<=575?92:w<=660?126:145,top=movie?70:w<=660?67:18;
 const avail=Math.max(145,h-bottom-top);
 const target=mix(24.8+spread*7.4,29.7,cadTime())+(movie?1.9:0);
 const unit=Math.max(target/avail,(w<=660?25.3:26)/(w-(small?26:305)));
 const mx=movie?w*.065:small?0:Math.min(80,w*.057),my=(top-bottom)*.5;
 cam.left=(-w/2-mx)*unit;cam.right=(w/2-mx)*unit;
 cam.top=(h/2+my)*unit;cam.bottom=(-h/2+my)*unit;
 cam.updateProjectionMatrix()
}
function pose(){
 let overhead=mode==='plan'?1:cadTime();
 const az=(1-overhead)*(-.71-.49*(1-t/18));
 const elev=mix(.53+spread*.045+(1-t/18)*.19,Math.PI/2-.0001,overhead);
 const y=mix(4.9+spread*4.2,-1.48,overhead);
 return {target:vec(0,y,0),dir:vec(Math.sin(az)*Math.cos(elev),Math.sin(elev),Math.cos(az)*Math.cos(elev))};
}
function cameraHome(){
 const {target,dir}=pose();controls.target.copy(target);cam.position.copy(target).addScaledVector(dir,66);cam.zoom=1;projection();controls.update();dirty=true
}
function motion(next){
 const old={p:cam.position.clone(),target:controls.target.clone(),zoom:cam.zoom,spread};
 stop();setMode(next);
 if(next==='plan'){floor=1;enabled.cad=true;t=0;layerUI();floorUI()}
 else t=18;
 changing={...old,at:performance.now(),end:next==='explode'?1:0};
 updateScene()
}
function tween(now){
 let c=changing,x=ease((now-c.at)/720);
 spread=mix(c.spread,c.end,x);
 const {target,dir}=pose();
 controls.target.lerpVectors(c.target,target,x);
 cam.position.lerpVectors(c.p,target.addScaledVector(dir,66),x);cam.zoom=mix(c.zoom,1,x);
 projection();updateScene();if(x===1)changing=null
}
function setMode(next){
 mode=next;
 for(const k of ['plan','model','explode'])press(k,k===mode);
 controls.enableRotate=mode!=='plan';controls.autoRotate=false;spin=false;press('rotate',false);
 el('floors').hidden=mode!=='plan';el('rotate').disabled=el('ghost').disabled=mode==='plan';
 if(mode==='plan')select(null);
}
function floorUI(){
 el('floors').replaceChildren();
 for(let i=1;i<=3;i++){
  const b=document.createElement('button');b.textContent=levels[i];b.setAttribute('aria-pressed',String(floor===i));
  b.onclick=()=>{floor=i;enabled.cad=true;floorUI();layerUI();updateScene()};el('floors').appendChild(b)
 }
}
function layerUI(){
 el('rows').replaceChildren();el('planLayer').replaceChildren();
 for(const [k] of [...groups,['cad']]){
 const btn=document.createElement('button');btn.className='row'+(enabled[k]?'':' off');
 btn.style.setProperty('--color',colors[k]||'#6ff3ff');
 btn.innerHTML='<i></i>'+names[k]+'<span>'+(counts[k]||'')+'</span>'+icon(enabled[k]?'eye':'off');
 btn.setAttribute('aria-label',(enabled[k]?'隐藏':'显示')+names[k]);btn.title=names[k];
 btn.onclick=()=>{enabled[k]=!enabled[k];if(k!=='cad'&&mode==='plan')motion('model');layerUI();updateScene()};
 (k==='cad'?el('planLayer'):el('rows')).append(btn)
 }
 el('all').textContent=groups.every(([k])=>enabled[k])?'全部隐藏':'全部显示'
}
el('all').onclick=()=>{let on=!groups.every(([k])=>enabled[k]);groups.forEach(([k])=>enabled[k]=on);layerUI();updateScene()};
el('fold').onclick=()=>el('layers').classList.toggle('open');
function select(o){
 if(selected)selected.mesh.material=materials[selected.k];selected=o;dirty=true;
 let box=el('inspect');box.hidden=!o;if(!o)return;
 o.mesh.material=highlight;
 box.innerHTML='<div class="line"><b>'+names[o.k]+' · '+levels[o.level]+'</b><button title="关闭详情">'+icon('close')+'</button></div><h3></h3>';
 box.querySelector('h3').textContent=o.id;box.querySelector('button').onclick=()=>select(null);
 for(const [name,value] of [['实体',o.ifc],['底标高',o.lo.toFixed(3)+' m'],['顶标高',o.hi.toFixed(3)+' m'],['外包尺寸',[o.size.x,o.size.z,o.size.y].map(v=>v.toFixed(2)).join(' × ')+' m']]){
 const d=document.createElement('div');d.className='line';d.innerHTML='<small>'+name+'</small><span>'+value+'</span>';box.append(d)
 }
}
const raycaster=new T.Raycaster();let down;
canvas.addEventListener('pointerdown',e=>{down=[e.clientX,e.clientY];el('layers').classList.remove('open')});
canvas.addEventListener('pointerup',e=>{
 if(!down||Math.hypot(e.clientX-down[0],e.clientY-down[1])>4||e.button!==0||mode==='plan')return;
 let bb=canvas.getBoundingClientRect();
 raycaster.setFromCamera(new T.Vector2((e.clientX-bb.left)/bb.width*2-1,1-(e.clientY-bb.top)/bb.height*2),cam);
 const hit=raycaster.intersectObjects(meshes.filter(m=>m.visible&&(!ghost||!['slab','roof','wall'].includes(m.userData.part.k))),false)[0];
 select(hit?.object.userData.part||null)
});
function reset(){changing=null;stop();setMode(mode);spread=mode==='explode'?1:0;select(null);updateScene();cameraHome()}
canvas.ondblclick=reset;el('reset').onclick=reset;
for(const k of ['plan','model','explode'])el(k).onclick=()=>motion(k);
function playUI(){
 el('play').innerHTML=icon(playing?'pause':'play');el('play').title=playing?'暂停转换':'播放转换动画';
 el('play').setAttribute('aria-label',el('play').title)
}
function stop(){playing=false;playUI()}
function seek(sec,manual=true){
 changing=null;spread=0;t=Math.max(0,Math.min(18,sec));
 if(mode!=='model')setMode('model');
 if(manual){stop();spin=false;controls.autoRotate=false;press('rotate',false);select(null)}
 updateScene();cameraHome()
}
function toggle(){
 if(playing){stop();updateScene();return}
 if(t>=18||mode!=='model'){enabled.cad=true;for(const [k] of groups)enabled[k]=true;ghost=false;press('ghost',false);layerUI();seek(0)}
 setMode('model');playing=true;changing=null;select(null);playUI()
}
el('play').onclick=toggle;
el('scrub').oninput=e=>seek(Number(e.target.value)/100);
el('speed').onclick=()=>{speed=({1:1.5,1.5:2,2:.5,.5:1})[speed];el('speed').textContent=speed+'×'};
stages.forEach(([s,sec],i)=>{
 let btn=document.createElement('button');btn.innerHTML='<em>0'+(i+1)+'</em>'+s;
 btn.onclick=()=>{if(!i)motion('plan');else seek(sec)};el('steps').append(btn)
});
el('rotate').onclick=()=>{stop();spin=!spin;controls.autoRotate=spin;press('rotate',spin);updateScene()};
el('ghost').onclick=()=>{ghost=!ghost;press('ghost',ghost);select(null);updateScene()};
for(const id of ['plus','minus'])el(id).onclick=()=>{stop();cam.zoom=Math.max(.48,Math.min(6,cam.zoom*(id==='plus'?1.18:1/1.18)));cam.updateProjectionMatrix();updateScene()};
el('full').onclick=()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();
el('info').onclick=()=>{stop();updateScene();$('dialog').showModal()};el('close').onclick=()=>$('dialog').close();
window.addEventListener('keydown',e=>{
 if($('dialog').open)return;
 if(e.key==='Escape'){select(null);el('layers').classList.remove('open')}
 if(e.code==='Space'&&!e.repeat){e.preventDefault();toggle()}
});
controls.addEventListener('start',()=>{if(playing){stop();updateScene()}if(spin){controls.autoRotate=spin=false;press('rotate',false)}});
controls.addEventListener('change',()=>dirty=true);
window.addEventListener('resize',resize);
function paint(){renderer.render(scene,cam);hud();dirty=false}
el('screenshot').onclick=()=>{
 paint();const img=document.createElement('canvas');img.width=canvas.width;img.height=canvas.height;
 const ctx=img.getContext('2d'),w=img.width,h=img.height;
 const g=ctx.createRadialGradient(w*.55,h*.39,0,w*.55,h*.39,w*.61);g.addColorStop(0,'#233950');g.addColorStop(1,'#0a1320');ctx.fillStyle=g;ctx.fillRect(0,0,w,h);ctx.drawImage(canvas,0,0);
 const a=document.createElement('a');a.download='CAD2BIM-001-'+mode+'.png';a.href=img.toDataURL();a.click()
};
let last=performance.now();
function frameLoop(now){
 const dt=Math.min(.12,(now-last)/1000);last=now;
 if(changing)tween(now);
 if(playing){const next=Math.min(18,t+dt*speed);if(next>=18)stop();seek(next,false)}
 controls.update(dt);
 if(dirty)paint();
 requestAnimationFrame(frameLoop)
}
resize();setMode('model');layerUI();playUI();updateScene();cameraHome();paint();
if(movie){
 const screen=document.createElement('canvas'),ctx=screen.getContext('2d',{alpha:false});
 screen.width=1920;screen.height=1080;
 const bg=ctx.createRadialGradient(1090,484,20,1090,484,1150);
 bg.addColorStop(0,'#253e53');bg.addColorStop(1,'#09111d');
 const teal='#74eee0',white='#ecf6ff',muted='#9db2c6';
 function text(s,x,y,size,color=white,bold=500,font='"Microsoft YaHei", sans-serif'){
  ctx.font=bold+' '+size+'px '+font;ctx.fillStyle=color;ctx.fillText(s,x,y)
 }
 function rect(x,y,w,h,c){ctx.fillStyle=c;ctx.fillRect(x,y,w,h)}
 const titles=['平面读图','主体结构','墙体生成','门窗与楼梯','坡屋面合拢','楼层展开','模型合成'];
 const tips=['首层建筑线稿 · 轴网配准','基础、柱、梁与楼板','按楼层拉伸墙体轮廓','定位洞口与垂直交通','六片坡面依次就位','分离楼层，观察空间关系','三层建筑 · IFC4'];
 const marks=[0,1.65,5.67,9.92,14.38,18.4,24.7];
 window.movieFrame=sec=>{
  const a=clamp((sec-17.8)/9.2),split=ease((sec-18.4)/2.2)*(1-ease((sec-24.7)/2.2));
  window.captureStep(Math.min(18,Math.max(0,sec)),split,ease(a)*2*Math.PI);
  ctx.fillStyle=bg;ctx.fillRect(0,0,1920,1080);ctx.drawImage(canvas,0,0,1920,1080);
  const step=marks.findLastIndex(m=>sec>=m);
  text('CAD2BIM',74,74,32,white,700,'Segoe UI');rect(246,48,2,30,'#405465');
  text('三维转换演示',270,72,22,muted);text('SAMPLE  001    /    IFC4',1558,73,21,teal,500,'Consolas');
  rect(76,296,48,3,teal);text('0'+(step+1)+'   /   07',75,348,24,teal,600,'Consolas');
  text(titles[step],72,423,49,white,600);text(tips[step],76,476,23,muted);
  rect(77,523,260,1,'#415266');text('构件数量',76,578,22,muted);
  text(String(models.filter(o=>o.mesh.visible).length),74,648,58,white,600,'Consolas');
  text('/ 611',201,646,27,muted,500,'Consolas');
  if(split>.85){
   ctx.globalAlpha=(split-.85)/.15;
   levelLabels.forEach((l,i)=>{
    let x=parseFloat(l.style.left),y=parseFloat(l.style.top);
    if(x>1660||y>930)return;
    rect(x,y,40,1,teal);text(levels[i+1],x+55,y+6,21);text('+'+['0.000','3.900','7.200','10.500'][i],x+117,y+6,20,teal,500,'Consolas')
   });ctx.globalAlpha=1
  }
  for(let i=0;i<7;i++){
   let x=77+i*254;rect(x,963,242,3,'#374c5e');rect(x,963,242*clamp((sec-marks[i])/((marks[i+1]||28)-marks[i])),3,teal);
   text('0'+(i+1),x,1009,20,i<=step?teal:muted,500,'Consolas');text(titles[i],x+42,1010,20,i===step?white:muted,i===step?600:400)
  }
  return screen.toDataURL('image/jpeg',.947).split(',')[1]
 }
}
if(movie||location.search.includes('capture')){
 window.captureStep=(sec,split=0,angle=0)=>{
  seek(sec);spread=split;setMode(split>0?'explode':'model');updateScene();cameraHome();
  cam.position.sub(controls.target).applyAxisAngle(vec(0,1,0),angle).add(controls.target);controls.update();paint()
 }
}else requestAnimationFrame(frameLoop);
document.body.dataset.ready='1';