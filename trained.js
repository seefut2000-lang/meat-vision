/* ใช้โมเดลที่เทรนแล้วในหน้าหลัก */
(()=>{
let M=null,cal=0;
try{const s=JSON.parse(localStorage.getItem('trained'));if(s){M=s.M;cal=s.cal||0}}catch(e){}
const keepM=()=>{try{M?localStorage.setItem('trained',JSON.stringify({M,cal})):localStorage.removeItem('trained')}catch(e){}};
const box=document.createElement('div');box.className='c';
box.innerHTML='<b>โมเดลที่เทรนแล้ว</b><label>โหลดโมเดล (model.json หรือ ZIP)<input type="file" id="tmf" accept=".json,.zip"></label><div id="tms" aria-live="polite"></div><label>ปรับเทียบกล้อง: วางชิ้นเดียวบนพื้นดำ แล้วใส่น้ำหนักจากตาชั่ง (ก.)<input type="number" id="tmg" min="0" step="0.01"></label><button id="tmc">ปรับเทียบ</button><button id="tmx">เลิกใช้โมเดล</button>';
document.querySelector('.r').prepend(box);
const say=()=>$('tms').textContent=!M?'ยังไม่ได้โหลดโมเดล':cal?'ใช้โมเดลอยู่ · ปรับเทียบแล้ว':'ใช้โมเดลอยู่ · ยังไม่ได้ปรับเทียบกล้อง ค่าอาจผิดมาก';

/* หาเส้นขอบและค่ารูปร่าง แบบเดียวกับ model.html */
const D=[[1,0],[1,1],[0,1],[-1,1],[-1,0],[-1,-1],[0,-1],[1,-1]];
function trace(start,fg,W,H){
  const at=(a,b)=>a>=0&&a<W&&b>=0&&b<H&&fg[b*W+a];
  let X=start%W,Y=(start-X)/W,back=4,first=null;const p=[];
  for(let n=0;n<W*H;n++){
    let d=-1;for(let k=1;k<=8;k++){const t=(back+k)%8;if(at(X+D[t][0],Y+D[t][1])){d=t;break}}
    if(d<0){p.push([X,Y]);break}
    if(!first)first=[X,Y,d];else if(X===first[0]&&Y===first[1]&&d===first[2])break;
    p.push([X,Y]);X+=D[d][0];Y+=D[d][1];back=(d+4)%8}
  return p}
const areaOf=p=>Math.abs(p.reduce((s,a,i)=>{const b=p[(i+1)%p.length];return s+a[0]*b[1]-b[0]*a[1]},0))/2;
function hull(p){
  const s=[...p].sort((a,b)=>a[0]-b[0]||a[1]-b[1]);
  const half=l=>{const h=[];for(const q of l){while(h.length>1){const a=h[h.length-2],b=h[h.length-1];
    if((b[0]-a[0])*(q[1]-a[1])-(b[1]-a[1])*(q[0]-a[0])>0)break;h.pop()}h.push(q)}h.pop();return h};
  return half(s).concat(half(s.reverse()))}
function shape(p){
  const area=areaOf(p),h=hull(p);let r=null;
  h.forEach((a,i)=>{const b=h[(i+1)%h.length],l=Math.hypot(b[0]-a[0],b[1]-a[1]);if(!l)return;
    const c=(b[0]-a[0])/l,s=(b[1]-a[1])/l,u=h.map(q=>q[0]*c+q[1]*s),v=h.map(q=>q[1]*c-q[0]*s);
    const w=Math.max(...u)-Math.min(...u),t=Math.max(...v)-Math.min(...v);if(!r||w*t<r[0]*r[1])r=[w,t]});
  return{area,perimeter:p.reduce((s,a,i)=>{const b=p[(i+1)%p.length];return s+Math.hypot(b[0]-a[0],b[1]-a[1])},0),
    length:Math.max(...r),width:Math.min(...r),solidity:area/areaOf(h)}}
function predict(f,k){
  const v={area:f.area*k*k,area_1_5:(f.area*k*k)**1.5,perimeter:f.perimeter*k,length:f.length*k,width:f.width*k,solidity:f.solidity};
  return M.features.reduce((s,n,i)=>s+M.coef[i]*(v[n]-M.mean[i])/M.scale[i],M.intercept)}

let view='both',full=true;
try{view=localStorage.getItem('view')||'both';full=localStorage.getItem('full')!=='0'}catch(e){}
const green2=(out,px)=>{for(const j of px){out.data[j*4+1]=230;out.data[j*4+3]=110}};
/* ขยายจากจุดสว่างชัดไปยังส่วนคล้ำที่ติดกัน แล้วอุดรูในชิ้น */
function grow(fg,weak,W,H){
  const st=[];for(let i=0;i<W*H;i++)if(fg[i])st.push(i);
  const near=j=>[j%W?j-1:-1,j%W<W-1?j+1:-1,j-W,j+W];
  while(st.length)for(const q of near(st.pop()))if(q>=0&&q<W*H&&!fg[q]&&weak(q)){fg[q]=1;st.push(q)}
  const bk=new Uint8Array(W*H),add=q=>{if(q>=0&&q<W*H&&!fg[q]&&!bk[q]){bk[q]=1;st.push(q)}};
  for(let i=0;i<W*H;i++)if(i<W||i>=W*(H-1)||i%W===0||i%W===W-1)add(i);
  while(st.length)near(st.pop()).forEach(add);
  for(let i=0;i<W*H;i++)if(!bk[i])fg[i]=1}
let way='auto',pts=[],done=false,lock=null,off5=0;
const reset=()=>{lock=null;off5=0;gs=[];shown=null};
let diff=0;
let found=[],gs=[],bgl=0,sens=40,ema=null,shown=null,lastN=0;
/* ลดจุดของเส้นขอบให้เป็นโพลิกอน (Ramer-Douglas-Peucker) สำหรับแสดงผล */
function simplify(p,e){if(p.length<3)return p;const a=p[0],b=p[p.length-1],dx=b[0]-a[0],dy=b[1]-a[1],l=Math.hypot(dx,dy);let m=0,k=0;
  for(let i=1;i<p.length-1;i++){const d=l?Math.abs(dy*(p[i][0]-a[0])-dx*(p[i][1]-a[1]))/l:Math.hypot(p[i][0]-a[0],p[i][1]-a[1]);if(d>m){m=d;k=i}}
  return m>e?simplify(p.slice(0,k+1),e).slice(0,-1).concat(simplify(p.slice(k),e)):[a,b]}
try{sens=+localStorage.getItem('sens')||40}catch(e){}
const oldDetect=detect,oldFrame=frame;
detect=function(){
  if(!M){oldDetect();return}
  if(way==='poly'){manual();return}
  const R=rect(),W=off.width=mask.width=R.w,H=off.height=mask.height=R.h;
  cv.height=Math.round(cv.width*H/W);
  ox.drawImage(src,R.x,R.y,W,H,0,0,W,H);
  if(isOld())oldTone(W,H);
  const d=ox.getImageData(0,0,W,H).data,fg=new Uint8Array(W*H),out=mx.createImageData(W,H);
  /* เทียบกับความสว่างพื้นหลัง (ค่ากลางของภาพ) ไม่ใช่ค่าคงที่ */
  const gray=new Uint8Array(W*H),hg=new Uint32Array(256);
  if(!stream||!ema||ema.length!==W*H)ema=null;
  for(let i=0;i<W*H;i++){let v=.299*d[i*4]+.587*d[i*4+1]+.114*d[i*4+2];
    if(ema&&Math.abs(v-ema[i])<30)v=ema[i]*.7+v*.3; /* เฉลี่ยข้ามเฟรมลด noise */
    gray[i]=Math.round(v);hg[gray[i]]++}
  if(stream)ema=Float32Array.from(gray);
  let bg=0,sum=hg[0];while(sum<W*H/2)sum+=hg[++bg];
  bgl=bg;
  for(let i=0;i<W*H;i++)if(gray[i]-bg>sens)fg[i]=1;
  if(full)grow(fg,q=>gray[q]-bg>sens*.5||d[q*4]-bg>sens,W,H);
  found=[];parts=[];const pix=[];
  const k=cal||M.image_size[0]/(stream?R.fw*900/1920:R.fw);
  for(let i=0;i<W*H;i++){if(fg[i]!==1)continue;const st=[i],px=[];fg[i]=2;let sx=0,sy=0;
    while(st.length){const j=st.pop(),a=j%W,b=(j-a)/W;px.push(j);sx+=a;sy+=b;
      for(const[dx,dy]of D){const X=a+dx,Y=b+dy,q=Y*W+X;if(X>=0&&X<W&&Y>=0&&Y<H&&fg[q]===1){fg[q]=2;st.push(q)}}}
    if(px.length<W*H*.0005||px.length>W*H*(full?.6:.25))continue;
    if(px.some(j=>j<W||j>=W*(H-1)||j%W===0||j%W===W-1))continue; /* ติดขอบ = ไม่ใช่ชิ้นเนื้อ */
    const c=trace(i,fg,W,H);if(c.length<3)continue;
    const f=shape(c),g=Math.max(0,predict(f,k));found.push(f);
    pix.push(px);parts.push({poly:simplify(c,full?1.5:3).map(q=>[q[0]/W,q[1]/H]),g:+g.toFixed(2),x:sx/px.length/W,y:sy/px.length/H});}
  /* ตัดจุดรบกวน: ชิ้นที่เล็กกว่า 15% ของชิ้นใหญ่สุด */
  const big=Math.max(0,...found.map(f=>f.area)),ok=found.map(f=>f.area>=big*.15);
  pix.filter((_,i)=>ok[i]).forEach(px=>green2(out,px));mx.putImageData(out,0,0);
  parts=parts.filter((_,i)=>ok[i]);found=found.filter((_,i)=>ok[i]);
  const total=parts.reduce((s,o)=>s+o.g,0);
  /* วัตถุเปลี่ยน: เริ่มนับใหม่ / เปลี่ยนน้อย: ใช้ค่ากลาง 15 ครั้งล่าสุด */
  diff=stream&&!lock&&gs.length&&(parts.length!==lastN||Math.abs(total-shown)>.3)?diff+1:0;
  if(!stream||!parts.length&&!lock||diff>=4){gs=[];shown=null;diff=0}
  if(!diff&&(parts.length||lock)){lastN=parts.length;gs.push(total)}gs=gs.slice(-15);
  const med=gs.length?[...gs].sort((a,b)=>a-b)[gs.length>>1]:0;
  if(stream&&lock){ /* ล็อกแล้ว: ปลดเมื่อวัตถุเปลี่ยนต่อเนื่อง 5 ครั้ง */
    off5=parts.length!==lock.parts.length&&!parts.length||Math.abs(total-lock.est)>.2?off5+1:0;
    if(off5<5){parts=lock.parts;found=lock.found;area=0;est=lock.est;shown=est;return}
    reset();gs=[total];est=0;return}
  if(shown===null||gs.length<8||Math.abs(med-shown)>.03)shown=med;
  area=0;est=+shown.toFixed(2);
  if(parts.length===1)parts[0].g=est;
  /* ค่าแกว่งไม่เกิน 0.08 กรัมใน 10 ครั้ง หรือครบ 15 ครั้ง = ล็อก */
  if(stream&&parts.length&&gs.length>=10){lock={parts,found,est};lastN=parts.length}};

/* วาดโพลิกอนเอง: จุดเก็บเป็นสัดส่วนของภาพที่ครอปแล้ว */
function manual(){
  const R=rect(),W=off.width=mask.width=R.w,H=off.height=mask.height=R.h;
  cv.height=Math.round(cv.width*H/W);ox.drawImage(src,R.x,R.y,W,H,0,0,W,H);
  if(isOld())oldTone(W,H);
  parts=[];found=[];area=0;est=0;
  if(!done)return;
  const tc=document.createElement('canvas');tc.width=W;tc.height=H;const t=tc.getContext('2d');
  t.beginPath();pts.forEach(p=>t.lineTo(p[0]*W,p[1]*H));t.closePath();t.fill();
  const a=t.getImageData(0,0,W,H).data,fg=new Uint8Array(W*H);let first=-1;
  for(let i=0;i<W*H;i++)if(a[i*4+3]>127){fg[i]=1;if(first<0)first=i}
  if(first<0)return;
  const out=mx.createImageData(W,H);green2(out,[...fg.keys()].filter(i=>fg[i]));mx.putImageData(out,0,0);
  const f=shape(trace(first,fg,W,H));if(!(f.area>0))return;
  est=+Math.max(0,predict(f,cal||M.image_size[0]/(stream?R.fw*900/1920:R.fw))).toFixed(2);
  found=[f];parts=[{g:est,poly:pts,x:pts.reduce((s,p)=>s+p[0],0)/pts.length,y:pts.reduce((s,p)=>s+p[1],0)/pts.length}]}
frame=function(){oldFrame();if(!M||!src)return;
  if(way==='poly'){$('info').textContent=done?'วัดจากโพลิกอนที่วาด':'แตะรอบชิ้นเนื้อทีละจุด แล้วกด “เสร็จ”';return}
  if(stream&&parts.length){$('info').textContent=lock?'🔒 ล็อกค่าแล้ว · '+parts.length+' ชิ้น':'กำลังวัด…';return}
  $('info').textContent=bgl>60?'พื้นหลังสว่างเกินไป ใช้พื้นดำด้านและลดแสงสะท้อน':'ทายด้วยโมเดล · '+parts.length+' ชิ้น'};
window.hasModel=()=>!!M;

/* โปรไฟล์กล้องจาก github.com/WWW-boop/camera-capture-config */
const PROFILES={"real": {"settings": {"14": 35.0, "15": -6.0, "21": 1, "28": 68.0, "39": 1, "45": 4600.0, "44": 1, "10": 0.0, "11": 32, "12": 64.0, "20": 50.0, "22": 300.0, "13": 0.0, "32": 0.0, "3": 1920.0, "4": 1080.0, "5": 60.000240000960005}}, "1": {"settings": {"14": 45.0, "15": -8.0, "21": null, "28": 68.0, "39": 1.0, "45": 4100.0, "44": 0.0, "10": 0.0, "11": 32.0, "12": 64.0, "20": 50.0, "22": 300.0, "13": 0.0, "32": 0.0, "3": 1920.0, "4": 1080.0, "5": 60.000240000960005}}, "2": {"settings": {"14": 45.0, "15": -8.0, "21": 1, "28": 68.0, "39": 1.0, "45": 4100.0, "44": 1.0}}, "Old": {"settings": {"14": 45.0, "15": -8.0, "21": 0, "28": 68.0, "39": 1.0, "45": 4100, "44": 0, "10": 0, "11": 32, "22": 300}, "old_tone": true}};
/* กรอบเขียวเดียวกับ camera_test.py: 900x850 บนภาพ 1920x1080 */
const green=()=>{const W=src.videoWidth,H=src.videoHeight,z=Math.min(W/1920,H/1080),w=900*z/W,h=850*z/H;
  return{x:1030/1920-w/2,y:528/1080-h/2,w,h}};
const curves=[[0,0,18,0,24,4,30,20,40,68,55,106,70,128,100,200,125,237,255,255],
 [0,0,30,2,46,3,50,6,55,12,60,32,70,65,90,104,110,148,140,202,160,232,255,255],
 [0,0,50,0,55,10,60,42,75,87,100,134,125,174,140,193,255,255]]; /* R, G, B */
const LUT=curves.map(c=>Uint8Array.from({length:256},(_,v)=>{let i=0;while(v>c[i+2])i+=2;
  return Math.round(c[i+1]+(c[i+3]-c[i+1])*(v-c[i])/(c[i+2]-c[i]))}));
let pname='real';try{pname=localStorage.getItem('profile')||'real';
  if(!localStorage.getItem('camv2')){localStorage.removeItem('crop');cal=0;keepM();localStorage.setItem('camv2','1')}}catch(e){}
if(!PROFILES[pname])pname='real';
const isOld=()=>!!(stream&&PROFILES[pname].old_tone);
function oldTone(W,H){const im=ox.getImageData(0,0,W,H),d=im.data;
  for(let i=0;i<d.length;i+=4){const r=LUT[0][d[i]],g=LUT[1][d[i+1]],b=LUT[2][d[i+2]],y=.22*(.299*r+.587*g+.114*b);
    d[i]=.78*r+y;d[i+1]=.78*g+y;d[i+2]=.78*b+y}
  ox.putImageData(im,0,0)}
const pbox=document.createElement('div');
pbox.innerHTML='<label>โปรไฟล์กล้อง<select id="pf"></select></label><div id="pfs" aria-live="polite"></div>';
box.append(pbox);
$('pf').replaceChildren(...Object.keys(PROFILES).map(n=>new Option(n,n,false,n===pname)));
async function applyProfile(){
  if(!stream)return;
  const t=stream.getVideoTracks()[0],c=t.getCapabilities?t.getCapabilities():{},s=PROFILES[pname].settings;
  const modes={},vals={},no=[],mode=v=>v?'continuous':'manual';
  if(s['21']!=null){modes.exposureMode=mode(s['21']);if(!s['21'])vals.exposureTime=2**s['15']*1e4}
  if(s['39']!=null){modes.focusMode=mode(s['39']);if(!s['39'])vals.focusDistance=s['28']}
  if(s['44']!=null){modes.whiteBalanceMode=mode(s['44']);if(!s['44'])vals.colorTemperature=s['45']}
  for(const[id,n]of[['10','brightness'],['11','contrast'],['12','saturation'],['20','sharpness']])if(s[id]!=null)vals[n]=s[id];
  for(const set of[modes,vals]){
    const adv=[];for(const[n,v]of Object.entries(set)){const cap=c[n];
      if(!cap||(Array.isArray(cap)?!cap.includes(v):v<cap.min||v>cap.max))no.push(n);else adv.push({[n]:v})}
    if(adv.length)try{await t.applyConstraints({advanced:adv})}catch(e){no.push(...adv.map(o=>Object.keys(o)[0]))}}
  const g=t.getSettings();
  $('pfs').textContent='ภาพ '+g.width+'×'+g.height+(no.length?' · ตั้งไม่ได้: '+no.join(', '):' · ส่งค่าให้กล้องแล้ว')+' · เบราว์เซอร์ตั้ง Gain/Gamma ไม่ได้'}
$('pf').onchange=()=>{pname=$('pf').value;try{localStorage.setItem('profile',pname)}catch(e){}gs=[];applyProfile()};
vd.addEventListener('playing',applyProfile);

/* ครอปมุมกล้อง: ลากคลุมเฉพาะพื้นดำ ค่าเก็บเป็นสัดส่วนของภาพเต็ม */
let crop=null,drag=null;
try{crop=JSON.parse(localStorage.getItem('crop'))}catch(e){}
const rect=()=>{const fw=src.videoWidth||src.width,fh=src.videoHeight||src.height,c=stream?crop||green():{x:0,y:0,w:1,h:1};
  return{fw,x:Math.round(c.x*fw),y:Math.round(c.y*fh),w:Math.round(c.w*fw),h:Math.round(c.h*fh)}};
const keepC=()=>{reset();pts=[];done=false;try{localStorage.setItem('crop',JSON.stringify(crop))}catch(e){}gs=[];if(src){frame()}};
const oldPaint=paint;
paint=function(){
  if(!M){oldPaint();return}
  const R=rect();if(isOld())x.drawImage(off,0,0,cv.width,cv.height);else x.drawImage(src,R.x,R.y,R.w,R.h,0,0,cv.width,cv.height);
  if(view!=='poly'&&!drag&&parts.length)x.drawImage(mask,0,0,cv.width,cv.height);
  if(way==='poly'&&!done&&pts.length){x.strokeStyle=x.fillStyle='#fde047';x.lineWidth=2;x.beginPath();
    pts.forEach(q=>x.lineTo(q[0]*cv.width,q[1]*cv.height));x.stroke();pts.forEach(q=>x.fillRect(q[0]*cv.width-3,q[1]*cv.height-3,6,6))}
  if(!drag){x.strokeStyle='#22ff88';x.lineWidth=3;
    if(view!=='mask')parts.forEach(o=>{x.beginPath();o.poly.forEach(q=>x.lineTo(q[0]*cv.width,q[1]*cv.height));x.closePath();x.stroke();
      x.fillStyle='#fde047';o.poly.forEach(q=>x.fillRect(q[0]*cv.width-3,q[1]*cv.height-3,6,6))});x.fillStyle='#fff';x.font='bold 18px system-ui';x.textAlign='center';x.fillStyle='#fff';
    parts.forEach(o=>x.fillText(o.g+'ก.',o.x*cv.width,o.y*cv.height-12))}
  else{x.strokeStyle='#fde047';x.lineWidth=3;x.strokeRect(drag.a.x*cv.width,drag.a.y*cv.height,(drag.b.x-drag.a.x)*cv.width,(drag.b.y-drag.a.y)*cv.height)}};
const at=e=>{const r=cv.getBoundingClientRect(),f=v=>Math.min(1,Math.max(0,v));return{x:f((e.clientX-r.left)/r.width),y:f((e.clientY-r.top)/r.height)}};
cv.onpointerdown=e=>{
  if(M&&src&&way==='poly'){if(done){pts=[];done=false}const p=at(e);pts.push([p.x,p.y]);frame();return}
  if(!M||!stream)return;cv.setPointerCapture(e.pointerId);drag={a:at(e),b:at(e)}};
cv.onpointermove=e=>{if(drag){drag.b=at(e);paint()}};
cv.onpointerup=e=>{if(!drag)return;const{a}=drag,b=at(e);drag=null;
  const w=Math.abs(b.x-a.x),h=Math.abs(b.y-a.y),c=stream?crop||green():{x:0,y:0,w:1,h:1};
  if(w>.1&&h>.1)crop={x:c.x+Math.min(a.x,b.x)*c.w,y:c.y+Math.min(a.y,b.y)*c.h,w:w*c.w,h:h*c.h};
  keepC()};
const cb=document.createElement('button');cb.textContent='กลับไปกรอบมาตรฐาน';cb.onclick=()=>{crop=null;keepC()};
const tip=document.createElement('div');tip.textContent='ลากนิ้วหรือเมาส์บนภาพ คลุมเฉพาะพื้นดำเพื่อครอป';
cv.after(tip,cb);

$('tmf').onchange=async e=>{const file=e.target.files[0];if(!file)return;
  try{let text;
    if(/\.zip$/i.test(file.name)){const j=(await JSZip.loadAsync(file)).file(/(^|\/)model\.json$/)[0];if(!j)throw 0;text=await j.async('string')}
    else text=await file.text();
    const m=JSON.parse(text);if(![m.features,m.mean,m.scale,m.coef,m.image_size].every(Array.isArray))throw 0;
    M=m;cal=0;gs=[];keepM();say();frame()
  }catch(err){$('tms').textContent='โหลดไม่ได้: ต้องเป็น model.json หรือ ZIP ที่มี model.json'}
  e.target.value=''};
$('tmc').onclick=()=>{const g=+$('tmg').value;
  if(!M||!src||found.length!==1||!(g>0)){$('tms').textContent='ต้องโหลดโมเดล เห็นเนื้อ 1 ชิ้นพอดี และใส่น้ำหนักก่อน';return}
  let lo=.05,hi=20;for(let i=0;i<60;i++){const mid=(lo+hi)/2;predict(found[0],mid)>g?hi=mid:lo=mid}
  if(Math.abs(predict(found[0],lo)-g)>.05){$('tms').textContent='ปรับเทียบไม่สำเร็จ ลองใช้ชิ้นอื่น';return}
  cal=lo;gs=[];keepM();say();frame()};
$('tmx').onclick=()=>{M=null;cal=0;gs=[];hist=[];keepM();say();frame()};
const sl=document.createElement('label');
sl.innerHTML='ความไวตรวจจับ (เลื่อนขวาถ้าจับพื้นหลังติดมา)<input type="range" id="sens" min="15" max="150">';
box.append(sl);$('sens').value=sens;
$('sens').oninput=()=>{sens=+$('sens').value;try{localStorage.setItem('sens',sens)}catch(e){}gs=[];if(src)frame()};
const wb=document.createElement('div');
wb.innerHTML='<label>วิธีจับวัตถุ<select id="way"><option value="auto">อัตโนมัติ</option><option value="poly">วาดโพลิกอนเอง</option></select></label><button id="pdone">เสร็จ</button><button id="pundo">ย้อนจุด</button><button id="again">วัดใหม่</button>';
box.append(wb);
const vb=document.createElement('div');
vb.innerHTML='<label>การแสดงผล<select id="view"><option value="both">Mask + โพลิกอน</option><option value="mask">Mask สีเขียว</option><option value="poly">โพลิกอน</option></select></label><label><input type="checkbox" id="full"> ตรวจจับส่วนคล้ำให้ครบ (เปลี่ยนแล้วต้องปรับเทียบใหม่)</label>';
box.append(vb);$('view').value=view;$('full').checked=full;
$('view').onchange=()=>{view=$('view').value;try{localStorage.setItem('view',view)}catch(e){}if(src)paint()};
$('full').onchange=()=>{full=$('full').checked;try{localStorage.setItem('full',full?'1':'0')}catch(e){}reset();if(src)frame()};
const sync=()=>{$('pdone').hidden=$('pundo').hidden=way!=='poly';if(src)frame()};
$('way').onchange=()=>{way=$('way').value;pts=[];done=false;reset();sync()};
$('pdone').onclick=()=>{if(pts.length<3){$('tms').textContent='ต้องแตะอย่างน้อย 3 จุด';return}done=true;say();frame()};
$('pundo').onclick=()=>{done=false;pts.pop();if(src)frame()};
$('again').onclick=()=>{pts=[];done=false;reset();if(src)frame()};
$('f').addEventListener('change',()=>{pts=[];done=false;reset()});
$('cam').addEventListener('click',()=>{reset()});
sync();say();
box.querySelector('b').textContent='โมเดลที่เทรนแล้ว (v6)';

/* ถ่ายรูป: ดาวน์โหลดทันที และเก็บลงชุดข้อมูลเดียวกับปุ่ม “ดาวน์โหลด ZIP” */
const shot=document.createElement('button');shot.textContent='📷 ถ่ายรูปบันทึก';
$('cam').before(shot);
shot.onclick=async()=>{
  if(!src){$('tms').textContent='เปิดกล้องหรือใส่รูปก่อน';return}
  const R=rect(),c=document.createElement('canvas');c.width=R.w;c.height=R.h;
  c.getContext('2d').drawImage(src,R.x,R.y,R.w,R.h,0,0,R.w,R.h);
  const g=+$('cr').value||0,img=c.toDataURL('image/jpeg',.95),now=new Date();
  const a=document.createElement('a');a.href=img;
  a.download='meat_'+now.toISOString().replace(/[:.]/g,'-')+'_'+(g?g+'g':'AI'+est+'g')+'.jpg';
  document.body.append(a);a.click();a.remove();
  try{await tx('readwrite',o=>o.add({time:now.toISOString(),type:P().name,grams:g||'',area_cm2:'',pieces:parts.length,view_cm:'',img}));
    $('tms').textContent='บันทึกรูปแล้ว · ในชุดข้อมูลมี '+await total()+' รูป'+(g?'':' (ยังไม่ได้ใส่น้ำหนักจริง)')}
  catch(e){$('tms').textContent='ดาวน์โหลดรูปแล้ว แต่เก็บลงชุดข้อมูลไม่ได้'}};
/* โหลดโมเดลที่มากับเว็บให้อัตโนมัติ (ค่าปรับเทียบเดิมยังอยู่) */
fetch('model.json',{cache:'no-store'}).then(r=>r.ok?r.json():Promise.reject()).then(m=>{M=m;keepM();say();if(src)frame()}).catch(say);
})();

/* เทียบค่าที่ AI ทาย กับค่าจากตาชั่ง */
(()=>{
let L=[];try{L=JSON.parse(localStorage.getItem('compare'))||[]}catch(e){}
const box=document.createElement('div');box.className='c';
box.innerHTML='<b>เทียบกับตาชั่ง</b><label>น้ำหนักจริง (ก.)<input type="number" id="cr" min="0" step="0.01"></label><label>ยอมให้คลาดเคลื่อนได้ (± ก.)<input type="number" id="ct" min="0" step="0.01" value="0.1"></label><button id="cb">เทียบและบันทึก</button><button id="cx">ล้างผลเทียบ</button><div id="cm" aria-live="polite" style="font-weight:700;margin:8px 0"></div><div id="cs"></div><table id="cl"></table>';
$('w').parentElement.after(box);
const show=()=>{
  const rows=[['AI (ก.)','จริง (ก.)','ต่าง (ก.)','ผล'],...L.slice(-10).reverse().map(r=>[r.a.toFixed(2),r.g.toFixed(2),(r.a-r.g>0?'+':'')+(r.a-r.g).toFixed(2),r.ok?'ตรง':'คลาดเคลื่อน'])];
  $('cl').replaceChildren(...(L.length?rows:[]).map(r=>{const tr=document.createElement('tr');r.forEach(v=>tr.append(Object.assign(document.createElement('td'),{textContent:v})));return tr}));
  $('cs').textContent=L.length?'ทดสอบ '+L.length+' ครั้ง · คลาดเคลื่อนเฉลี่ย '+(L.reduce((s,r)=>s+Math.abs(r.a-r.g),0)/L.length).toFixed(2)+' ก. · อยู่ในเกณฑ์ '+L.filter(r=>r.ok).length+' ครั้ง':''};
const keepL=()=>{try{localStorage.setItem('compare',JSON.stringify(L))}catch(e){}};
$('cb').onclick=()=>{const g=+$('cr').value,t=+$('ct').value,a=est;
  if(!window.hasModel()||!src||!parts.length||!(g>0)){$('cm').textContent='ต้องโหลดโมเดล ให้ AI ตรวจเจอชิ้นเนื้อ และใส่น้ำหนักจริงก่อน';return}
  const d=a-g,ok=Math.abs(d)<=t+1e-9;L.push({a,g,ok});keepL();show();$('cr').value='';
  $('cm').textContent='AI '+a.toFixed(2)+' ก. · จริง '+g.toFixed(2)+' ก. · '+(ok?'ตรงตามเกณฑ์':'คลาดเคลื่อน')+' '+(d>0?'+':'')+d.toFixed(2)+' ก. ('+(Math.abs(d)/g*100).toFixed(1)+'%)'};
$('cx').onclick=()=>{L=[];keepL();show();$('cm').textContent=''};
show();
})();
