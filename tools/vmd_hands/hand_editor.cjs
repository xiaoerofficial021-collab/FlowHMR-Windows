"use strict";
const fs=require("node:fs"),vm=require("node:vm"),path=require("node:path"),assert=require("node:assert/strict");
const html=fs.readFileSync(path.join(__dirname,"hand_editor.html"),"utf8");
const src=id=>html.split('<script id="'+id+'">')[1].split("</script>")[0];
new vm.Script(src("ui"));
const H=vm.runInNewContext(src("core")+"\nHandVMD",{TextDecoder});
const cp={左:"8db6",右:"8945",親:"9065",指:"8e77",人:"906c",中:"9286",薬:"96f2",小:"8fac",手:"8ee8",首:"8ef1","１":"8250","２":"8251","３":"8252"};
const bones=H.names("双","整手",true);
function fixture(skip=()=>false){
 const head=Buffer.alloc(54);head.write("Vocaloid Motion Data 0002");
 const records=[];
 for(let f=0;f<8;f++)for(const key of bones){
  if(skip(key,f))continue;
  const r=Buffer.alloc(111);
  const name=key.replace(/人指(\d)/,(_,n)=>"人指"+"０１２３"[n]);
  Buffer.from([...name].map(c=>cp[c]||Buffer.from(c).toString("hex")).join(""),"hex").copy(r);
  r.writeUInt32LE(f,15);r.writeFloatLE(4.5,19);r.writeFloatLE(f===0?Math.SQRT1_2:0,31);
  r.writeFloatLE(f===0?-Math.SQRT1_2:1,43);r.fill(111,47);records.push(r);
 }
 head.writeUInt32LE(records.length,50);
 return Buffer.concat([head,...records,Buffer.alloc(20)]);
}
const opt={start:1,end:5,sample:0,side:"左",finger:"食指",wrist:false,fade:2};
const src0=fixture(),s=H.read(src0);
assert.equal(s.tracks.size,32);
const get=(s,k,f)=>H.getQ(s.v,s.tracks.get(k).index.get(f));
const angle=q=>2*Math.acos(q[3])*180/Math.PI;
H.apply(s,opt);
const selected=new Set();
for(const k of H.names("左","食指",false)){
 for(let f=1;f<=5;f++){
  const p=s.tracks.get(k).index.get(f);for(let i=0;i<16;i++)selected.add(p+i);
  const q=get(s,k,f);assert.ok(Math.abs(angle(q)-[0,90*7/27,90*20/27,90,90*20/27,90*7/27][f])<.0001);
  assert.ok(q[0]<0);
 }
}
for(let i=0;i<src0.length;i++)if(!selected.has(i))assert.equal(s.bytes[i],src0[i]);
const once=Buffer.from(s.bytes);
H.apply(s,{...opt,side:"双",finger:"整手",wrist:true,start:3,end:3});
assert.equal(s.history.length,2);
assert.ok(Math.abs(angle(get(s,"右手首",3))-90)<.0001);
H.undo(s);assert.deepEqual(Buffer.from(s.bytes),once);
H.undo(s);assert.deepEqual(Buffer.from(s.bytes),src0);assert.equal(s.cost,0);
const sparse=H.read(fixture((k,f)=>k==="左人指1"&&f===3));
const sparseBytes=Buffer.from(sparse.bytes);
assert.equal(H.plan(sparse,opt).added,1);
H.apply(sparse,opt);
assert.equal(sparse.count,s.count);
const dense=H.read(once);
for(const k of bones)for(let f=0;f<8;f++){
 const at=sparse.tracks.get(k).index.get(f)-31,ref=dense.tracks.get(k).index.get(f)-31;
 assert.deepEqual(Buffer.from(sparse.bytes.subarray(at,at+111)),once.subarray(ref,ref+111));
}
H.undo(sparse);assert.deepEqual(Buffer.from(sparse.bytes),sparseBytes);
const short=H.read(fixture((k,f)=>k==="左人指2"&&f>=6));
assert.throws(()=>H.apply(short,opt),/边界/);
const dup=H.read(src0),dupBytes=Buffer.from(dup.bytes);
dupBytes.writeUInt32LE(0,dup.tracks.get("左人指1").index.get(5)-16);
assert.throws(()=>H.apply(H.read(dupBytes),opt),/重键/);
const seg=H.read(fixture((k,f)=>!!(f>0&&f<7)));
const save={...opt,sample:1,start:4,end:4};
for(const k of bones){
 const p=seg.tracks.get(k).index.get(7);
 seg.v.setFloat32(p-12,11.5,true);
}
const untouched=Buffer.from(seg.bytes),initial=H.read(untouched);
assert.equal(H.plan(seg,save).added,9);
H.apply(seg,save);
const changed=Buffer.from(seg.bytes);
assert.equal(seg.count,73);
const copy=H.read(changed);
assert.equal(copy.count,73);
for(const k of bones){
 const tr=copy.tracks.get(k);
 if(!k.startsWith('左人指'))assert.equal(tr.index.size,2);
 else {
  assert.equal(tr.index.size,5);
  assert.ok(!tr.index.has(1));
  for(const f of [3,4,5]){
   const expected=90*(1-(f===4?1:f)/7);
   const a=get(copy,k,f);
   assert.ok(Math.abs(2*Math.acos(Math.abs(a[3]))*180/Math.PI-expected)<.00001);
   assert.equal(copy.v.getFloat32(tr.index.get(f)-12,true),4.5+f);
  }
 }
 for(const f of [0,7]){
   const at=tr.index.get(f)-31,ref=initial.tracks.get(k).index.get(f)-31;
   assert.deepEqual(changed.subarray(at,at+111),untouched.subarray(ref,ref+111));
 }
}
assert.deepEqual(changed.subarray(-20),untouched.subarray(-20));
H.apply(seg,{...save,start:0,end:0,side:"双",finger:"整手",wrist:true});
H.apply(seg,{...save,start:7,end:7,side:"双",finger:"整手",wrist:true});
assert.ok(seg.history.length===3);
H.undo(seg);H.undo(seg);assert.deepEqual(Buffer.from(seg.bytes),changed);
H.undo(seg);assert.deepEqual(Buffer.from(seg.bytes),untouched);assert.equal(seg.cost,0);
const unsafe=H.read(untouched);
unsafe.bytes[unsafe.tracks.get("左人指1").index.get(7)+19]=7;
const init=Buffer.from(unsafe.bytes);
assert.throws(()=>H.apply(unsafe,save),/非线性/);
assert.deepEqual(Buffer.from(unsafe.bytes),init);
H.apply(unsafe,{...save,side:"右"});H.undo(unsafe);
assert.deepEqual(Buffer.from(unsafe.bytes),init);
const invalid=H.read(untouched);
invalid.v.setFloat32(invalid.tracks.get("左人指3").index.get(7)-12,NaN,true);
const original=Buffer.from(invalid.bytes);
assert.throws(()=>H.apply(invalid,save),/无效位移/);
assert.deepEqual(Buffer.from(invalid.bytes),original);

const missing=H.read(fixture(k=>k==="左人指2"));
assert.throws(()=>H.apply(missing,opt),/缺少/);H.apply(missing,opt,true);
assert.equal(missing.history.length,1);
const bad=H.read(src0);
bad.v.setFloat32(bad.tracks.get("左人指3").index.get(5)+4,NaN,true);
const beforeBad=Buffer.from(bad.bytes);
assert.throws(()=>H.apply(bad,opt),/无效/);assert.deepEqual(Buffer.from(bad.bytes),beforeBad);
assert.throws(()=>H.apply(s,{...opt,sample:9}),/帧范围/);
assert.throws(()=>H.read(src0.subarray(0,60)),/截断/);
assert.throws(()=>H.read(Buffer.alloc(55)),/0002/);
console.log("PASS: 32 tracks, short-arc SLERP, edge fade, unrelated bytes, both hands + wrist, stacked undo, sparse samples, boundary keys, tail, missing/curved/invalid input");
// Exercise the actual load, save and undo handlers in an offline mock page.
const {test}=require("node:test");
test("sparse file UI, single-finger download and undo",async()=>{
 const nodes=new Map();
 let saved,filename;
 const getElementById=id=>{
   if(!nodes.has(id))nodes.set(id,{value:"0",checked:false,classList:{toggle(){}},
     get valueAsNumber(){return Number(this.value);},replaceChildren(){},pause(){}});
   return nodes.get(id);
 };
 const document={getElementById,body:{append(){}},querySelectorAll(){return [];},
   createElement(){return {click(){filename=this.download;},remove(){}};}};
 const env=vm.createContext({document,HandVMD:H,Blob,
   URL:{createObjectURL(blob){saved=blob;return "blob:test";}},setTimeout(){}});
 const $=getElementById;
 $("side").value="左";$("finger").value="食指";
 const input=new Blob([untouched]);input.name="sample.vmd";env.file=input;
 vm.runInContext(src("ui"),env);
 await vm.runInContext("openMotion(file)",env);
 $("sample").value="1";$("start").value="4";$("end").value="4";
 $("start").oninput();
 assert.equal($("apply").disabled,false);assert.equal($("save").disabled,true);
 assert.match($("check").textContent,/补入 9 键/);
 $("apply").onclick();assert.equal($("save").disabled,false);
 $("save").onclick();assert.match(filename,/^sample_手势修补_\d+\.vmd$/);
 assert.deepEqual(Buffer.from(await saved.arrayBuffer()),changed);
 $("undo").onclick();assert.equal($("save").disabled,true);
 assert.deepEqual(Buffer.from(vm.runInContext("state.bytes",env)),untouched);
});
require('node:test')('grip editor · side, sign, thumb protection, undo',()=>{
  for(const side of ['左','右']){
    const input=fixture(),state=H.read(input),keys=H.names(side,'小指',false);
    for(const name of keys)for(let i=1;i<=6;i++){
      const p=state.tracks.get(name).index.get(i);
      state.v.setFloat32(p+8,Math.sin(.78)*(side==='右'?-1:1),true);
      state.v.setFloat32(p+12,Math.cos(.78),true);
    }
    const saved=Buffer.from(state.bytes);
    H.apply(state,{...opt,grip:true,side,finger:'整手',sample:3,start:3,end:3,strength:1,fade:0});
    for(const key of bones){
      for(let f=0;f<8;f++){
        const p=state.tracks.get(key).index.get(f);
        if(f===3&&keys.includes(key)){
          const q=get(state,key,f);
          assert.ok((side==='右'?1:-1)*q[2]*q[3]>0);
        }else assert.deepEqual(Buffer.from(state.bytes.slice(p,p+16)),saved.slice(p,p+16));
      }
    }
    H.undo(state);assert.deepEqual(Buffer.from(state.bytes),saved);
  }
});
