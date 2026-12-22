import {requestModule} from '../src/compiled-module.js';
import {explorerWasm,generalWasm,nativeOnly} from './wasm-package.js';
// One synchronous SIMD decoder per worker. HTTP and shared caches stay in the coordinator.
import {captureBootstrap,copyRgbRows,ProbeMissError} from './codec-input.js';
import {HttpRangeSource} from './range-source.js';
const params=new URLSearchParams(location.search);
const variant=params.get('variant')||'simd';
const useGeneral=params.get('pkg')==='general';
const wasmAsset=useGeneral?generalWasm:explorerWasm;
const threads=variant.includes('threads')?Number(params.get('threads')||1):1;
let wasm,RangeImage,RangePyramid,decode,decodeSealedTile,verifyFileChecksum;const contexts=new Map();
const littleEndian=new Uint8Array(Uint32Array.of(1).buffer)[0]===1;
const MAX_SCRATCH_BYTES=16*1024*1024;
let rgbaScratch=null,rgbaScratch32=null,sourceCanvas=null,sourceContext=null,displayCanvas=null,displayContext=null;
const BITMAP_OPTS={colorSpaceConversion:'none',premultiplyAlpha:'none'};
function expandRgbToRgba(rgb,pixels){
  const bytes=pixels*4;
  let rgba,rgba32;
  if(bytes<=MAX_SCRATCH_BYTES){
    if(!rgbaScratch||rgbaScratch.byteLength<bytes){
      rgbaScratch=new Uint8ClampedArray(bytes);
      rgbaScratch32=new Uint32Array(rgbaScratch.buffer);
    }
    rgba=rgbaScratch.byteLength===bytes?rgbaScratch:rgbaScratch.subarray(0,bytes);
    rgba32=rgbaScratch32;
  }else{
    rgba=new Uint8ClampedArray(bytes);
    rgba32=new Uint32Array(rgba.buffer);
  }
  if(littleEndian){
    const len=rgb.length;
    let i=0,j=0;
    const end=len-12;
    for(;i<=end;i+=12,j+=4){
      rgba32[j]=0xff000000|(rgb[i+2]<<16)|(rgb[i+1]<<8)|rgb[i];
      rgba32[j+1]=0xff000000|(rgb[i+5]<<16)|(rgb[i+4]<<8)|rgb[i+3];
      rgba32[j+2]=0xff000000|(rgb[i+8]<<16)|(rgb[i+7]<<8)|rgb[i+6];
      rgba32[j+3]=0xff000000|(rgb[i+11]<<16)|(rgb[i+10]<<8)|rgb[i+9];
    }
    for(;i<len;i+=3,j++)rgba32[j]=0xff000000|(rgb[i+2]<<16)|(rgb[i+1]<<8)|rgb[i];
  }else{
    for(let i=0,j=0;i<rgb.length;i+=3,j+=4){rgba[j]=rgb[i];rgba[j+1]=rgb[i+1];rgba[j+2]=rgb[i+2];rgba[j+3]=255;}
  }
  return rgba;
}
function canvasContext(existing,existingCtx,width,height){
  if(!existing){
    const canvas=new OffscreenCanvas(width,height);
    return [canvas,canvas.getContext('2d',{alpha:false})];
  }
  if(existing.width!==width)existing.width=width;
  if(existing.height!==height)existing.height=height;
  return [existing,existingCtx];
}
const ready=(async()=>{
  if(!['simd','relaxed','threads','relaxed-threads'].includes(variant))throw Error('Unknown Explorer package');
  if(variant.includes('threads')&&!crossOriginIsolated)throw Error('Rayon mode requires cross-origin isolation');
  const m=await import(wasmAsset(variant,'imij.js'));
  RangeImage=m.RangeImage;RangePyramid=m.RangePyramid;decode=m.decode;decodeSealedTile=m.decodeSealedTile;verifyFileChecksum=m.verifyFileChecksum;
  const module=params.get('compiled-module')==='1'?await requestModule(variant,wasmAsset(variant,'imij_bg.wasm')):undefined;
  const instance=await m.default(module?{module_or_path:module}:undefined);
  if(variant.includes('threads'))await m.initThreadPool(threads);
  wasm=instance;
  postMessage({type:'ready',tier:m.simdTier(),threads,variant,wasmBytes:wasm.memory.buffer.byteLength});
})().catch(e=>postMessage({type:'ready-error',message:String(e)}));
let chain=Promise.resolve();
async function run({id,job}){
  await ready;
  if(!wasm)throw Error('decoder initialization failed');
  if(nativeOnly&&!useGeneral&&job.kind!=='native'&&job.kind!=='pixels')throw Error('Explorer requires V4 native IMI images');
  if(job.kind==='index'){
    if(job.probe){
      try{
        const probe={length:job.probe.length,head:new Uint8Array(job.probe.head),tailStart:job.probe.tailStart,tail:new Uint8Array(job.probe.tail)};
        const result=captureBootstrap(probe,job.sha256,RangeImage,job.regions||[],{verifyChecksum:true});
        if(result.info?.hasFileChecksum){
          postMessage({type:'result',id,needFull:true,contextKeys:[],worker:location.href,wasmBytes:wasm.memory.buffer.byteLength});
          return;
        }
        postMessage({type:'result',id,...result,verifiedChecksum:false,contextKeys:[],worker:location.href,wasmBytes:wasm.memory.buffer.byteLength},[result.bootstrap]);
        return;
      }catch(e){
        if(e instanceof ProbeMissError){
          postMessage({type:'result',id,needFull:true,contextKeys:[],worker:location.href,wasmBytes:wasm.memory.buffer.byteLength});
          return;
        }
        throw e;
      }
    }
    const encoded=new Uint8Array(job.encoded);
    let verifiedChecksum=false;
    if(typeof verifyFileChecksum==='function'){
      verifiedChecksum=!!verifyFileChecksum(encoded);
    }
    const result=captureBootstrap(encoded,job.sha256,RangeImage,job.regions||[],verifiedChecksum?{verifyChecksum:false}:{});
    postMessage({type:'result',id,...result,verifiedChecksum,encoded:job.encoded,contextKeys:[],worker:location.href,wasmBytes:wasm.memory.buffer.byteLength},[result.bootstrap,job.encoded]);
    return;
  }
  let rgb,rgba,rgbaView,rgbaReader,missing=[],ms=0;const decodeSpans=[];
  if(job.kind==='pixels'){if(job.rgba)rgba=new Uint8ClampedArray(job.rgba);else rgb=new Uint8Array(job.rgb);}
  else if(job.kind==='tiles'){
    const single=job.tiles.length===1&&job.tiles[0].x===0&&job.tiles[0].y===0&&
      job.tiles[0].width===job.width&&job.tiles[0].height===job.height;
    if(!single)rgb=new Uint8Array(job.width*job.height*3);
    for(const tile of job.tiles){
      const t=performance.now(),decoded=tile.checksummedV4?decodeSealedTile(new Uint8Array(tile.encoded)):decode(new Uint8Array(tile.encoded),1);ms+=performance.now()-t;decodeSpans.push([performance.timeOrigin+t,performance.timeOrigin+performance.now()]);
      if(decoded.width!==tile.width||decoded.height!==tile.height||decoded.channels!=='Rgb'||decoded.sample!=='U8')throw Error('tile decoded geometry/sample');
      if(!tile.checksummedV4&&tile.expectedHash!==undefined){
        const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',decoded.pixels)),v=>v.toString(16).padStart(2,'0')).join('');
        if(hash!==tile.expectedHash)throw Error('native/browser decoded tile mismatch');
      }
      if(single)rgb=decoded.pixels;
      else copyRgbRows(decoded.pixels,rgb.subarray((tile.y*job.width+tile.x)*3),tile.width,tile.height,tile.width*3,job.width*3);
    }
  }else{
    let ctx=contexts.get(job.key);
    if(!ctx){
      const source=new HttpRangeSource('',job.length,'"memory"');
      if(job.kind==='native'){
        for(const span of job.openingRanges)source.add(span.start,new Uint8Array(span.bytes));
        source.trim();
      }else source.seedBootstrap(new Uint8Array(job.bootstrap),job.sha256);
      source.opening=false;
      ctx={source,reader:null};contexts.set(job.key,ctx);
      while(contexts.size>2){const [key,old]=contexts.entries().next().value;old.reader?.free();contexts.delete(key);}
    }
    for(const span of job.ranges||[])ctx.source.add(span.start,new Uint8Array(span.bytes));ctx.source.trim();
    const started=performance.now();
    try{
      if(job.kind==='native'){
        if(ctx.codingProfile!==job.codingProfile){
          ctx.reader?.free();
          ctx.reader=null;
          ctx.codingProfile=job.codingProfile;
        }
        ctx.reader??=job.codingProfile===undefined
          ?new RangePyramid(job.length,ctx.source.read,undefined,threads,job.verify)
          :RangePyramid.openProfile(job.codingProfile,job.length,ctx.source.read,undefined,threads,job.verify);
      }else{
        ctx.reader??=new RangeImage(job.length,ctx.source.read,!job.verifiedChecksum);
      }
      if(job.kind==='native'){
        if(job.displayWidth&&!job.expectedHash&&!job.verify&&typeof ctx.reader.decodeRegionRgba==='function'){
          const canZeroCopy=job.keepPixels===false&&typeof ctx.reader.decodeRegionRgbaPtr==='function'&&!(typeof SharedArrayBuffer!=='undefined'&&wasm.memory.buffer instanceof SharedArrayBuffer);
          if(canZeroCopy){
            const ptr=ctx.reader.decodeRegionRgbaPtr(BigInt(job.viewId),job.x,job.y,job.width,job.height);
            rgbaView=new Uint8ClampedArray(wasm.memory.buffer,ptr,job.width*job.height*4);
            rgbaReader=ctx.reader;
          }else{
            rgba=ctx.reader.decodeRegionRgba(BigInt(job.viewId),job.x,job.y,job.width,job.height);
          }
        }else{
          rgb=ctx.reader.decodeRegion(BigInt(job.viewId),job.x,job.y,job.width,job.height);
        }
      }
      else if(job.output==='rgba'){
        const canZeroCopy=job.displayWidth&&job.keepPixels===false&&!job.expectedHash&&!job.verify&&typeof createImageBitmap==='function'&&typeof ctx.reader.decodeRegionRgbaPtr==='function'&&!(typeof SharedArrayBuffer!=='undefined'&&wasm.memory.buffer instanceof SharedArrayBuffer);
        if(canZeroCopy){
          const ptr=ctx.reader.decodeRegionRgbaPtr(job.x,job.y,job.width,job.height);
          rgbaView=new Uint8ClampedArray(wasm.memory.buffer,ptr,job.width*job.height*4);
          rgbaReader=ctx.reader;
        }else{
          rgba=ctx.reader.decodeRegionRgba(job.x,job.y,job.width,job.height);
        }
      }
      else rgb=ctx.reader.decodeRegion(job.x,job.y,job.width,job.height);
    }catch(e){if(!ctx.source.pending.size)throw e;missing=[...ctx.source.pending.values()];ctx.source.pending.clear();}finally{ms=performance.now()-started;decodeSpans.push([performance.timeOrigin+started,performance.timeOrigin+performance.now()]);}
    // Retain the checked opening cache, not a second copy of fetched pixel payloads.
    ctx.source.blocks=ctx.source.blocks.filter(b=>b.pinned);ctx.source.retained=ctx.source.blocks.reduce((n,b)=>n+b.bytes.length,0);ctx.source.trim();
  }
  let bitmap,pixelHash,resizeMs=0,expandMs=0;
  async function toBitmap(rgbaData){
    const imageData=new ImageData(rgbaData,job.width,job.height);
    if(typeof createImageBitmap==='function'){
      return job.displayWidth===job.width&&job.displayHeight===job.height
        ?await createImageBitmap(imageData,BITMAP_OPTS)
        :await createImageBitmap(imageData,{...BITMAP_OPTS,resizeWidth:job.displayWidth,resizeHeight:job.displayHeight,resizeQuality:'high'});
    }
    [sourceCanvas,sourceContext]=canvasContext(sourceCanvas,sourceContext,job.width,job.height);
    sourceContext.putImageData(imageData,0,0);
    if(job.displayWidth===job.width&&job.displayHeight===job.height)return sourceCanvas.transferToImageBitmap();
    [displayCanvas,displayContext]=canvasContext(displayCanvas,displayContext,job.displayWidth,job.displayHeight);displayContext.imageSmoothingQuality='high';displayContext.drawImage(sourceCanvas,0,0,job.displayWidth,job.displayHeight);return displayCanvas.transferToImageBitmap();
  }
  if(rgb){
    if(job.expectedHash||job.verify){const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',rgb)),v=>v.toString(16).padStart(2,'0')).join('');pixelHash=hash;if(job.expectedHash&&hash!==job.expectedHash)throw Error('native/browser decoded tile mismatch');}
    if(job.displayWidth){
      const started=performance.now(),expanded=expandRgbToRgba(rgb,job.width*job.height);
      expandMs=performance.now()-started;
      // Avoid OffscreenCanvas GPU-process IPC contention across parallel workers:
      // createImageBitmap decodes/resizes ImageData directly without a 2D canvas.
      bitmap=await toBitmap(expanded);
      resizeMs=performance.now()-started;
    }
  }else if(rgbaView&&job.displayWidth){
    const started=performance.now();
    try{bitmap=await toBitmap(rgbaView);}finally{rgbaReader?.releaseRgbaScratch?.();}
    resizeMs=performance.now()-started;
  }else if(rgba&&job.displayWidth){
    const started=performance.now();
    bitmap=await toBitmap(rgba);
    resizeMs=performance.now()-started;
  }
  const result={type:'result' ,id,missing,ms,decodeSpans,bitmap,pixelHash,resizeMs,expandMs,decodedPixels:(rgb||rgba||rgbaView)&&job.kind!=='pixels'?job.width*job.height:0,worker:location.href,wasmBytes:wasm.memory.buffer.byteLength,contextKeys:[...contexts.keys()],metadataBytes:[...contexts.values()].reduce((n,c)=>n+c.source.retained,0)};
  if(rgbaView&&job.displayWidth){
    const transfer=bitmap?[bitmap]:[];
    postMessage(result,transfer);
  }else if(rgba&&job.displayWidth){
    const transfer=bitmap?[bitmap]:[];
    if(job.kind!=='pixels'&&job.keepPixels!==false){result.rgba=rgba;transfer.push(rgba.buffer);}
    postMessage(result,transfer);
  }else if(rgba){if(job.expectedHash||job.verify||job.displayWidth)throw Error('RGBA region requires caller verification and display');result.rgba=rgba;postMessage(result,[rgba.buffer]);}
  else if(rgb){const transfer=bitmap?[bitmap]:[];if(job.kind!=='pixels'&&job.keepPixels!==false){result.pixels=rgb;transfer.push(rgb.buffer);}postMessage(result,transfer);}else postMessage(result);
}
self.onmessage=({data})=>{if(data.type==='compiled-module-response')return;chain=chain.then(()=>run(data)).catch(e=>postMessage({type:'error',id:data.id,message:String(e.message||e)}));};
