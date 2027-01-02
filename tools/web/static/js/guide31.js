// Contiguous arrays, no JS object per tracked landmark.
export function decodeGuide31(buffer,n) {
  if(!(buffer instanceof ArrayBuffer) || !Number.isInteger(n) || n<1 || buffer.byteLength!==315*4*n)return null;
  const data=new Float32Array(buffer);
  let offset=0;
  const take=k=>data.subarray(offset,(offset+=k*n));
  return {xy:take(84),measured:take(2),reliability:take(2),cut:take(1),body:take(210),P:take(12),lens:take(4)};
}
