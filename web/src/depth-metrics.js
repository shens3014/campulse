export function regionMedian(data,w,h,box) {
  if (!box || box.some(v=>!Number.isFinite(v)) || box[0]<0 || box[1]<0 || box[2]>1 || box[3]>1 || box[2]<=box[0] || box[3]<=box[1]) return null;
  const values=[];
  for(let y=Math.floor(box[1]*h);y<Math.ceil(box[3]*h);y++) for(let x=Math.floor(box[0]*w);x<Math.ceil(box[2]*w);x++){const v=data[y*w+x];if(Number.isFinite(v))values.push(v);}
  if(values.length<9)return null;
  values.sort((a,b)=>a-b);return values[Math.floor(values.length/2)];
}
export function depthRegions(p) {
  if(![0,11,12].every(i=>p?.[i]?.visibility>=.75))return null;
  const n=p[0],l=p[11],r=p[12],s=Math.abs(l.x-r.x),cx=(l.x+r.x)/2,cy=(l.y+r.y)/2;
  if(s<.12 || Math.abs(n.x-cx)>s*.25 || Math.abs(l.y-r.y)>s*.2)return null;
  return {face:[n.x-s*.12,n.y-s*.12,n.x+s*.12,n.y+s*.08],chest:[cx-s*.18,cy+s*.12,cx+s*.18,cy+s*.35]};
}
export function contrast(face,chest) {
  const denominator=Math.abs(face)+Math.abs(chest);
  return Number.isFinite(face)&&Number.isFinite(chest)&&denominator>1e-6 ? (face-chest)/denominator : null;
}
