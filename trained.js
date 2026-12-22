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

let found=[],gs=[];
const oldDetect=detect,oldFrame=frame;
detect=function(){
  if(!M){oldDetect();return}
  const W=off.width=mask.width=src.videoWidth||src.width,H=off.height=mask.height=src.videoHeight||src.height;
  ox.drawImage(src,0,0,W,H);
  const d=ox.getImageData(0,0,W,H).data,fg=new Uint8Array(W*H),out=mx.createImageData(W,H);
  /* กล้องสด: ตรวจเฉพาะในกรอบเหลือง / รูปที่ใส่: ตรวจทั้งภาพ */
  const L=stream?W*.2:0,T=stream?H*.15:0;
  for(let i=0;i<W*H;i++){const a=i%W,b=(i-a)/W;if(a<L||a>=W-L||b<T||b>=H-T)continue;
    if(Math.round(.299*d[i*4]+.587*d[i*4+1]+.114*d[i*4+2])>M.threshold)fg[i]=1}
  found=[];parts=[];
  const k=cal||M.image_size[0]/W;
  for(let i=0;i<W*H;i++){if(fg[i]!==1)continue;const st=[i],px=[];fg[i]=2;let sx=0,sy=0;
    while(st.length){const j=st.pop(),a=j%W,b=(j-a)/W;px.push(j);sx+=a;sy+=b;
      for(const[dx,dy]of D){const X=a+dx,Y=b+dy,q=Y*W+X;if(X>=0&&X<W&&Y>=0&&Y<H&&fg[q]===1){fg[q]=2;st.push(q)}}}
    if(px.length<W*H*.0005)continue;
    const c=trace(i,fg,W,H);if(c.length<3)continue;
    const f=shape(c),g=Math.max(0,predict(f,k));found.push(f);
    parts.push({g:+g.toFixed(2),x:sx/px.length/W,y:sy/px.length/H});
    for(const j of px){out.data[j*4+1]=230;out.data[j*4+3]=110}}
  mx.putImageData(out,0,0);
  gs.push(parts.reduce((s,o)=>s+o.g,0));gs=stream?gs.slice(-5):gs.slice(-1);
  area=0;est=+[...gs].sort((a,b)=>a-b)[gs.length>>1].toFixed(2)};
frame=function(){oldFrame();if(M&&src)$('info').textContent='ทายด้วยโมเดล · '+parts.length+' ชิ้น'};
window.hasModel=()=>!!M;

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
say();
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
