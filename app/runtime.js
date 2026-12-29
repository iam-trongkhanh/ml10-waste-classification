// Ảnh chỉ tồn tại trong tab này. Trình duyệt lấy tệp tĩnh cùng miền.
const element = document;
const server = (() => {
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = new URL('./',location.href).href;
  const sessions = new Map();
  let info;
  async function information() {
    info ??= fetch('./metadata.json').then(r=>{
      if (!r.ok) throw new Error('metadata.json');
      return r.json();
    }).catch(err=>{info=null;throw err;});
    return info;
  }
  function load(member) {
    const file=member.file;
    if (!sessions.has(file)) {
      const pending=ort.InferenceSession.create('./'+file,{executionProviders:['wasm']})
        .catch(err=>{ sessions.delete(file); throw err; });
      sessions.set(file,pending);
    }
    return sessions.get(file);
  }
  function canvas(w,h) {
    const c=document.createElement('canvas');
    c.width=w; c.height=h;
    return c.getContext('2d',{willReadFrequently:true});
  }
  function quality(gray) {
    function stats(a) {
      const mean=a.reduce((s,x)=>s+x,0)/a.length;
      return [mean,Math.sqrt(a.reduce((s,x)=>s+(x-mean)**2,0)/a.length)];
    }
    const [mu,sd]=stats(gray);
    if (mu<22 || mu>240 || sd<9)
      return 'Ảnh quá tối, quá sáng hoặc ít chi tiết. Hãy chụp lại trên nền tương phản.';
    const edges=[];
    for(let y=2;y<222;y++) for(let x=2;x<222;x++) {
      const i=y*224+x;
      let sum=8*gray[i];
      for(const j of [-225,-224,-223,-1,1,223,224,225]) sum-=gray[i+j];
      edges.push(Math.max(0,Math.min(255,sum)));
    }
    return stats(edges)[1]<7?'Ảnh có thể bị mờ. Hãy lấy nét vào một vật rồi chụp lại.':'';
  }
  function overlay(im,cam) {
    const mask=canvas(9,9);
    const pixels=mask.createImageData(9,9);
    cam.forEach((x,i)=>pixels.data.set([Math.round(255*x),0,0,255],4*i));
    mask.putImageData(pixels,0,0);
    const f=Math.min(1,960/Math.max(im.width,im.height));
    const w=Math.max(1,Math.round(im.width*f)),h=Math.max(1,Math.round(im.height*f));
    const ctx=canvas(w,h);
    ctx.drawImage(mask.canvas,0,0,w,h);
    const map=ctx.getImageData(0,0,w,h);
    for(let i=0;i<map.data.length;i+=4) {
      const x=map.data[i]/255;
      const a=x<.5?[20,84,166]:[255,215,70];
      const b=x<.5?[255,215,70]:[239,37,27];
      for(let k=0;k<3;k++) map.data[i+k]=a[k]+(b[k]-a[k])*(2*x-(x<.5?0:1));
      map.data[i+3]=x*255*.68;
    }
    ctx.putImageData(map,0,0);
    ctx.globalCompositeOperation='destination-over';
    ctx.drawImage(im,0,0,w,h);
    ctx.fillStyle='white';ctx.fillRect(0,0,w,h);
    return ctx.canvas.toDataURL('image/jpeg',.9);
  }
  // Cùng bộ lọc tam giác với PIL Resize(BILINEAR). Khi thu nhỏ, mỗi điểm
  // đầu ra nhận cả vùng lân cận và trọng số ở rìa được chuẩn hóa lại.
  function coefficients(length,side) {
    const scale=length/side,radius=Math.max(1,scale);
    return Array.from({length:side},(_,i)=>{
      const center=(i+.5)*scale;
      const first=Math.max(0,Math.floor(center-radius+.5));
      const end=Math.min(length,Math.floor(center+radius+.5));
      const weights=new Float64Array(end-first);
      let sum=0;
      for (let j=first;j<end;j++) {
        const w=Math.max(0,1-Math.abs((j+.5-center)/radius));
        weights[j-first]=w;
        sum+=w;
      }
      for(let k=0;k<weights.length;k++) weights[k]=Math.round(weights[k]/sum*(1<<22));
      return {first,weights};
    });
  }
  // Lọc ngang rồi dọc, làm tròn về 8 bit sau mỗi lượt như PIL.
  function resize(rgb,w,h,side) {
    const horizontal=coefficients(w,side),vertical=coefficients(h,side);
    const temp=new Uint8ClampedArray(h*side*3),out=new Uint8ClampedArray(side*side*3);
    function pixel(src,offset,stride,weights,dst,d) {
      let r=1<<21,g=r,b=r;
      for (let j=0;j<weights.length;j++,offset+=stride) {
        r+=src[offset]*weights[j];
        g+=src[offset+1]*weights[j];
        b+=src[offset+2]*weights[j];
      }
      dst[d]=r>>22; dst[d+1]=g>>22; dst[d+2]=b>>22;
    }
    for(let y=0;y<h;y++) for(let x=0;x<side;x++) {
      const {first,weights}=horizontal[x];
      pixel(rgb,4*(y*w+first),4,weights,temp,3*(y*side+x));
    }
    for(let y=0;y<side;y++) for(let x=0;x<side;x++) {
      const {first,weights}=vertical[y];
      pixel(temp,3*(first*side+x),3*side,weights,out,3*(y*side+x));
    }
    return out;
  }
  function views(rgb,side) {
    const n=side*side, batch=new Float32Array(n*6);
    const mean=[.485,.456,.406],sd=[.229,.224,.225];
    for(let c=0;c<3;c++) {
      const mu=Math.fround(mean[c]),sigma=Math.fround(sd[c]);
      for(let i=0;i<n;i++) {
        const value=Math.fround(Math.fround(rgb[3*i+c]/255)-mu)/sigma;
        batch[n*c+i]=value;
        batch[n*(c+3)+i+side-1-2*(i%side)]=value;
      }
    }
    return new ort.Tensor('float32',batch,[2,3,side,side]);
  }
  // Với lớp cuối lấy trung bình rồi nhân trọng số, đạo hàm điểm lớp theo mỗi
  // vị trí bằng trọng số chia diện tích. Bỏ lật trước khi gộp các bản đồ.
  function composite(maps,cls) {
    const cam=new Float32Array(81);
    for (const {side,data} of maps) {
      const area=side*side;
      for(let flip=0;flip<2;flip++) {
        const base=(flip*9+cls)*area;
        const at=(x,y)=>Math.max(0,data[base+y*side+(flip?side-1-x:x)])/area;
        for(let i=0;i<81;i++) {
          const x=Math.max(0,(i%9+.5)*side/9-.5);
          const y=Math.max(0,(Math.floor(i/9)+.5)*side/9-.5);
          const x0=Math.floor(x),y0=Math.floor(y);
          const x1=Math.min(side-1,x0+1),y1=Math.min(side-1,y0+1);
          const dx=x-x0,dy=y-y0;
          cam[i]+=((1-dy)*((1-dx)*at(x0,y0)+dx*at(x1,y0))+
                  dy*((1-dx)*at(x0,y1)+dx*at(x1,y1)))/(2*maps.length);
        }
      }
    }
    const peak=Math.max(...cam);
    return peak ? cam.map(v=>v/peak) : cam;
  }
  async function classify(data) {
    const im=new Image();
    im.src=data;
    try {await im.decode();} catch {return {error:'Không đọc được ảnh. Hãy thử ảnh JPG, PNG hoặc WebP khác.'};}
    if(im.width*im.height>25000000 || Math.min(im.width,im.height)<32)
      return {error:'Mỗi chiều cần ít nhất 32 pixel và toàn ảnh tối đa 25 triệu pixel.'};
    const m=await information();
    if(m.members.length!==3 || m.scales.join(',')!=='224,256,288' || m.classes.length!==9)
      throw new Error('Cấu hình phân loại không đầy đủ.');
    const nets=await Promise.all(m.members.map(load));
    const start=performance.now();
    const {width:w,height:h}=im,ctx=canvas(w,h);
    ctx.fillStyle='white';ctx.fillRect(0,0,w,h);
    ctx.drawImage(im,0,0);
    const rgba=ctx.getImageData(0,0,w,h).data;
    ctx.canvas.width=ctx.canvas.height=0;
    const gray=new Float32Array(224*224),maps=[],probabilities=Array(9).fill(0);
    for (const side of m.scales) {
      const rgb=resize(rgba,w,h,side);
      if(side===224) for(let i=0;i<gray.length;i++)
        gray[i]=Math.round(rgb[3*i]*.299+rgb[3*i+1]*.587+rgb[3*i+2]*.114);
      const image=views(rgb,side);
      for(const net of nets) {
        const {prob,maps:spatial}=await net.run({image});
        if(prob.data.length!==18 || spatial.data.length!==18*(side/32)**2)
          throw new Error('Kích thước đầu ra không đúng.');
        for(let c=0;c<9;c++) probabilities[c]+=(prob.data[c]+prob.data[c+9])/18;
        maps.push({side:side/32,data:spatial.data});
      }
    }
    const top3=m.classes.map((label,i)=>({label,score:probabilities[i]}))
      .sort((a,b)=>b.score-a.score).slice(0,3);
    const cam=composite(maps,m.classes.indexOf(top3[0].label));
    const q=quality(gray);
    return {top3,probabilities,heatmap:overlay(im,cam),quality:q,threshold:m.threshold,
      uncertain:!!q||top3[0].score<m.threshold,elapsed_ms:Math.round(performance.now()-start)};
  }
  return {classify,information};
})();
