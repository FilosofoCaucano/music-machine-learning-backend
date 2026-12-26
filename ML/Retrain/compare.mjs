// The network of the thesis and the retrained one over recordings from outside, with the code of the web app.
//
//     node compare.mjs <folder of the web app> <folder of recordings> weights.bin
//
// Each recording is a .f32 file: mono, 16 kHz, 32-bit floats, named like 03_Guitarra.f32.
import { pathToFileURL } from 'node:url';
import { readFileSync, readdirSync } from 'node:fs';
const [app, D, ...candidates] = process.argv.slice(2);
const W=`${app}/src/recognizer/`, R=pathToFileURL(W).href;
const F=await import(R+'features.js'), N=await import(R+'network.js');
const layout=JSON.parse(readFileSync(W+'layout.json'));
const load=(p)=>{const b=readFileSync(p);return N.unpack(b.buffer.slice(b.byteOffset,b.byteOffset+b.length),layout)};
const ORDER=["Bandola","Charango","Guitarra","Requinto","Bombo","Cajon","Chajchas","Guacharaca","Ocarina","Quena","Toyo","Zampoña"];
const FAM=[0,0,0,0,1,1,1,1,2,2,2,2];
const dct=Array.from({length:20},(_,k)=>Float64Array.from({length:128},(_,m)=>Math.sqrt((k?2:1)/128)*Math.cos((Math.PI*k*(2*m+1))/256)));
export function windowed(mel,at){const T=mel.length/128,img=new Float32Array(128*128),db=new Float64Array(128*128);let top=-1e9;
 for(let f=0;f<128;f++)for(let m=0;m<128;m++){const v=10*Math.log10(Math.max(1e-10,mel[((at+f)%T)*128+m]));db[f*128+m]=v;if(v>top)top=v}
 const mean=new Float64Array(128);for(let i=0;i<db.length;i++){const v=Math.max(-80,db[i]-top);img[(i%128)*128+(i>>7)]=v/80+1;mean[i%128]+=v/128}
 return [img,Float32Array.from(dct,r=>r.reduce((s,c,m)=>s+c*mean[m],0)/50)]}
const files=readdirSync(D).filter(f=>f.endsWith('.f32')).sort();
const old=load(W+'weights.bin');
const news=candidates.map(load);
const score=news.map(()=>[0,0]);let o=[0,0];
for(const f of files){const b=readFileSync(`${D}/${f}`),sig=new Float32Array(b.buffer.slice(b.byteOffset,b.byteOffset+b.length));
 const y=ORDER.indexOf(f.slice(3,-4).normalize('NFC'));const mel=F.melPower(sig);const best=p=>p.indexOf(Math.max(...p));
 const a=best([...N.predict(old,F.spectrogram(mel),F.mfcc(mel)).probabilities]);o[0]+=a===y;o[1]+=FAM[a]===FAM[y];
 const T=mel.length/128,n=Math.max(1,Math.min(5,1+Math.floor((T-128)/64)));const wins=Array.from({length:n},(_,i)=>windowed(mel,i*64));
 const line=[f,ORDER[a]];
 news.forEach((w,j)=>{const p=Array(12).fill(0);for(const [im,c] of wins)N.predict(w,im,c).probabilities.forEach((v,i)=>p[i]+=Math.log(v+1e-4));const k=best(p);score[j][0]+=k===y;score[j][1]+=FAM[k]===FAM[y];line.push(ORDER[k])});
 console.log(line.join(' | '))}
console.log(files.length,'old exact/family',o,'new',JSON.stringify(score));
