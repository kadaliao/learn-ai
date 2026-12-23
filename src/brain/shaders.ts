// 所有几何都从同一张节点纹理 uN 取位置和状态，布局变形、生长、放电只需改纹理。
// 行0: xyz 位置, w 生长 0..1     行1: x 点亮, y 高亮(0 暗 1 常 2 亮), z 放电时刻, w 放电强度(负=抑制)
export const COMMON = /* glsl */ `
uniform highp sampler2D uN; uniform float uTime, uTree, uFocus, uPx;
vec4 n0(float i){ return texelFetch(uN, ivec2(int(i+.5),0),0); }
vec4 n1(float i){ return texelFetch(uN, ivec2(int(i+.5),1),0); }
float h11(float p){ p=fract(p*.1031); p*=p+33.33; p*=p+p; return fract(p); }
float depthFade(float vz){ return clamp(exp(-max(0., -vz-uFocus)/105.), .1, 1.); }
float dimBy(float hl){ return hl<1. ? mix(.12,1.,hl) : 1.+(hl-1.)*.7; }
`
const RIBBON = /* glsl */ `
vec4 ribbon(vec3 p, vec3 q, float w, float side, out float vz, out float cov){
  vec4 a = modelViewMatrix*vec4(p,1.), b = modelViewMatrix*vec4(q,1.);
  vec2 d = normalize((b.xy-a.xy)+vec2(1e-5,0.)); vz=a.z;
  float minw = -a.z*uPx*.55; float ww = max(w,minw); cov=clamp(w/ww,.06,1.);
  a.xy += vec2(-d.y,d.x)*side*ww; return projectionMatrix*a;
}`
export const dendriteVert = /* glsl */ `
${COMMON}${RIBBON}
attribute vec3 iP, iQ; attribute vec4 iR; attribute vec3 iC; // iR: r0,r1,dist0,dist1
attribute float iN;
varying vec3 vC; varying float vD, vS, vA, vPulse, vNeg, vGrow;
void main(){
  vec4 a=n0(iN), s=n1(iN); float t=position.x;
  float dist=mix(iR.z,iR.w,t); vD=dist; vS=position.y;
  vGrow=smoothstep(.42,1.,a.w)*1.12;
  float age=uTime-s.z, st=abs(s.w);
  vPulse = age>0. ? st*exp(-age*1.15)*exp(-pow((dist-age*1.5)*4.2,2.)) + st*.3*exp(-age*2.2) : 0.;
  vNeg = step(s.w,0.);
  vec3 sway = vec3(sin(uTime*.5+iN*3.+dist*4.),cos(uTime*.42+iN*5.+dist*3.),sin(uTime*.37+iN))*dist*dist*.35;
  float w = mix(iR.x,iR.y,t)*(1.+vPulse*1.2+s.x*.35);
  float vz, cov; gl_Position = ribbon(a.xyz+mix(iP,iQ,t)+sway, a.xyz+mix(iP,iQ,t+.05)+sway, w, position.y, vz, cov);
  vA = depthFade(vz)*dimBy(s.y)*mix(cov,1.,min(.6,vPulse)); 
  vec3 ghost = mix(vec3(.43,.40,.66), iC, .42);
  vC = mix(ghost*.3, iC*.85, s.x) ;
}`
export const dendriteFrag = /* glsl */ `
varying vec3 vC; varying float vD, vS, vA, vPulse, vNeg, vGrow;
void main(){
  if(vGrow<.004||vD>vGrow) discard;
  float e = 1.-abs(vS); float tip = exp(-pow((vGrow-vD)*14.,2.))*step(vGrow,1.1);
  vec3 c = vC + mix(vC*2.+vec3(.4), vec3(.75,.08,.3), vNeg)*vPulse*.8 + vec3(.8,.75,1.)*tip;
  gl_FragColor = vec4(c*vA*smoothstep(0.,.7,e), 1.);
}`
export const axonVert = /* glsl */ `
${COMMON}${RIBBON}
attribute vec3 iE; attribute vec4 iS; attribute vec2 iHl; attribute vec3 iCa, iCb; attribute vec2 iW; // iE: a,b,seed  iS: 强度,脉冲起点,脉冲强度,时长  iW: 宽(脑),宽(树)
varying vec3 vC; varying float vT, vSide, vA, vG, vW, vP, vL, vSeed;
vec3 hash3(float s){ return vec3(h11(s),h11(s+7.7),h11(s+13.3))*2.-1.; }
vec3 bez(vec3 a, vec3 b, vec3 c, vec3 d, float t){ float u=1.-t; return a*u*u*u+3.*b*u*u*t+3.*c*u*t*t+d*t*t*t; }
void main(){
  vec4 a=n0(iE.x), b=n0(iE.y); float L=distance(a.xyz,b.xyz)+.001;
  vec3 r1=hash3(iE.z), r2=hash3(iE.z+31.);
  vec3 dir=(b.xyz-a.xyz);
  vec3 c1=mix(a.xyz+dir*.3+r1*L*.2-a.xyz*.12, a.xyz+vec3(dir.x*.08,L*.42,dir.z*.08)+r1*L*.03, uTree);
  vec3 c2=mix(a.xyz+dir*.72+r2*L*.2-b.xyz*.1, b.xyz-vec3(dir.x*.3,L*.3,dir.z*.3)+r2*L*.03, uTree);
  float t0=min(.2,1.4/L), t1=1.-min(.25,2.3/L);
  float t=mix(t0,t1,position.x), dt=.012;
  vec3 wob=vec3(sin(t*19.+iE.z*9.),cos(t*17.+iE.z*5.),sin(t*23.+iE.z*3.))*.32*sin(t*3.1416)*(1.-uTree*.5);
  vec3 p=bez(a.xyz,c1,c2,b.xyz,t)+wob, q=bez(a.xyz,c1,c2,b.xyz,t+dt)+wob;
  vT=position.x; vSide=position.y; vW=iS.x; vL=L; vSeed=iE.z;
  vG=smoothstep(0.,.5,b.w)*step(.3,a.w);
  float age=uTime-iS.y, head=age/max(iS.w,.01);
  vP = (age>0.&&head<1.35) ? iS.z*(exp(-pow((vT-head)*L*.16,2.)*4.)+ .5*smoothstep(head-.42,head,vT)*step(vT,head)) : 0.;
  float w=mix(iW.x,iW.y*mix(1.,.62,t),uTree);
  float varic=1.+.5*pow(max(0.,sin(t*L*.55+iE.z*40.)),8.);
  w*= (1.+iS.x*1.5)*varic*(1.+vP*1.5);
  float vz, cov; gl_Position=ribbon(p,q,w,position.y,vz,cov);
  vA=depthFade(vz)*dimBy(min(iHl.x,2.))*mix(cov,1.,min(.8,vP));
  vC=mix(iCa,iCb,smoothstep(.2,.8,t));
}`
export const axonFrag = /* glsl */ `
uniform float uTime, uTree;
varying vec3 vC; varying float vT, vSide, vA, vG, vW, vP, vL, vSeed;
void main(){
  if(vG<.004||vT>vG+.001) discard;
  float e=smoothstep(0.,.75,1.-abs(vSide));
  vec3 ghost=mix(vec3(.42,.39,.68),vC,.42)*mix(.13,.24,uTree);
  vec3 c=mix(ghost, vC*.62, smoothstep(.02,.8,vW));
  float f=fract(vT*vL*.035-uTime*.22+vSeed*7.);                       // 训练过的突触上常驻的小电流
  c+= (vC+.35)*exp(-pow((f-.5)*9.,2.))*vW*.75;
  float tip=exp(-pow((vG-vT)*vL*.35,2.))*step(vG,.999);
  c+= vec3(.85,.8,1.)*tip + (vC*1.6+vec3(.9))*vP;
  gl_FragColor=vec4(c*vA*e,1.);
}`
export const somaVert = /* glsl */ `
${COMMON}
attribute float iN; attribute vec3 iC; attribute vec2 iZ; // 尺寸, seed
varying vec2 vU; varying vec3 vC; varying float vLit,vA,vP,vNeg,vSeed,vHl;
void main(){
  vec4 a=n0(iN), s=n1(iN); vU=position.xy*5.2; vC=iC; vLit=s.x; vSeed=iZ.y; vHl=s.y;
  float age=uTime-s.z; vP=age>0.?abs(s.w)*exp(-age*1.7)*clamp(uFocus/130.,.45,1.):0.; vNeg=step(s.w,0.);
  float g=smoothstep(.36,.75,a.w); g*=1.+.25*sin(g*3.1416);
  vec4 mv=modelViewMatrix*vec4(a.xyz,1.);
  mv.xy+=position.xy*5.2*iZ.x*g*(1.+vP*.35+max(0.,s.y-1.)*.25);
  vA=depthFade(mv.z)*dimBy(s.y)*step(.01,g); gl_Position=projectionMatrix*mv;
}`
export const somaFrag = /* glsl */ `
uniform float uTime; varying vec2 vU; varying vec3 vC; varying float vLit,vA,vP,vNeg,vSeed,vHl;
void main(){
  float r=length(vU), an=atan(vU.y,vU.x);
  float edge=.92+.13*cos(an*3.+vSeed*6.3)+.07*sin(an*5.+vSeed*20.)+.03*sin(an*9.-uTime*.6+vSeed*9.);
  float body=smoothstep(edge,edge-.34,r), rim=exp(-pow((r-edge+.12)*7.,2.));
  vec2 nu=vU-vec2(cos(vSeed*50.),sin(vSeed*50.))*.16; float nuc=smoothstep(.42,.24,length(nu)), nucl=smoothstep(.15,.06,length(nu-.05));
  float grain=.82+.18*sin(vU.x*23.+vSeed*90.)*sin(vU.y*27.-vSeed*40.);
  vec3 ghost=mix(vec3(.46,.42,.72),vC,.5);
  vec3 c=ghost*(body*.13+rim*.34+nuc*.12+nucl*.25);
  vec3 lit=vC*(body*.62*grain+rim*.5)+mix(vC,vec3(1.),.55)*(nuc*.4+nucl*.6)+vC*.2*exp(-r*1.35);
  c=mix(c,lit,vLit);
  vec3 hot=mix(vC*1.4+vec3(.8),vec3(.85,.1,.35),vNeg);
  c+=hot*vP*(body*.62+.32*exp(-r*1.6));
  c+=max(0.,vHl-1.)*(vC+.3)*(.75*exp(-pow((r-1.55-.05*sin(uTime*2.))*15.,2.))*(.62+.38*sin(an*3.+uTime*.7)));
  float cut=smoothstep(2.6,1.7,r);
  gl_FragColor=vec4(c*vA*cut,1.);
}`
export const boutonVert = /* glsl */ `
${COMMON}
attribute vec3 iE; attribute vec4 iS; attribute vec3 iCa; attribute vec2 iHl; attribute vec4 iO; // iO: 方向+尺寸
varying vec2 vU; varying vec3 vC; varying float vA;
void main(){
  vec4 a=n0(iE.x), b=n0(iE.y); vec3 d=normalize(a.xyz-b.xyz+vec3(.001));
  vec3 p=b.xyz+normalize(d+iO.xyz*.75)*2.7;
  float age=uTime-iS.y-iS.w; float pop=age>0.?exp(-age*1.5)*iS.z:0.;
  vU=position.xy*2.; vC=iCa*(1.+pop*2.);
  vec4 mv=modelViewMatrix*vec4(p,1.); mv.xy+=position.xy*2.*iO.w*(smoothstep(.05,.7,iS.x)+pop*.6);
  vA=depthFade(mv.z)*dimBy(min(iHl.x,2.))*smoothstep(.9,1.,b.w); gl_Position=projectionMatrix*mv;
}`
export const boutonFrag = /* glsl */ `
varying vec2 vU; varying vec3 vC; varying float vA;
void main(){ float r=length(vU); if(r>1.) discard; gl_FragColor=vec4((vC*smoothstep(1.,.2,r)*.8+vec3(.5)*smoothstep(.5,0.,r))*vA,1.); }`
export const sparkVert = /* glsl */ `
${COMMON}
attribute vec3 iV; attribute vec4 iT; // iT: 出生时刻, 寿命, 尺寸, 色相混合
attribute vec3 iC; varying vec2 vU; varying vec3 vC;
void main(){
  float k=(uTime-iT.x)/iT.y; float on=step(0.,k)*step(k,1.);
  vec3 p=position; vec4 mv=modelViewMatrix*vec4(p+iV*(1.-exp(-k*2.6)),1.);
  gl_PointSize=on*iT.z*(1.-k*.6)*(260./-mv.z)/ (uPx*900.); vC=mix(iC,vec3(1.),iT.w)*pow(1.-k,1.6)*on;
  gl_Position=on>0.?projectionMatrix*mv:vec4(2.,2.,2.,1.);
}`
export const sparkFrag = /* glsl */ `
varying vec3 vC; void main(){ float r=length(gl_PointCoord-.5)*2.; if(r>1.) discard; gl_FragColor=vec4(vC*pow(1.-r,1.6),1.); }`
export const shellVert = /* glsl */ `
attribute float groove; varying vec3 vN, vV; varying float vG;
void main(){ vN=normalize(normalMatrix*normal); vec4 mv=modelViewMatrix*vec4(position,1.); vV=normalize(-mv.xyz); vG=groove; gl_Position=projectionMatrix*mv; }`
export const shellFrag = /* glsl */ `
uniform float uShell, uLit; varying vec3 vN, vV; varying float vG;
void main(){
  float f=1.-abs(dot(normalize(vN),normalize(vV)));
  float rim=pow(f,3.2), sulc=smoothstep(.62,.95,vG);
  vec3 c=mix(vec3(.20,.15,.46),vec3(.52,.42,.92),rim)*(rim*.5+sulc*.10+.016);
  gl_FragColor=vec4(c*uShell*(.8+uLit*.35),1.);
}`
export const dustVert = /* glsl */ `
${COMMON}
attribute vec4 iD; varying float vB; 
void main(){ vec3 p=position+vec3(sin(uTime*.05*iD.x+iD.w*6.),cos(uTime*.04*iD.y+iD.w*9.),sin(uTime*.03*iD.z))*9.;
  vec4 mv=modelViewMatrix*vec4(p,1.); gl_PointSize=(1.+iD.w*2.2)*(180./-mv.z)/(uPx*900.); vB=(.05+.16*iD.w*iD.w)*smoothstep(12.,60.,-mv.z); gl_Position=projectionMatrix*mv; }`
export const dustFrag = /* glsl */ `
varying float vB; void main(){ float r=length(gl_PointCoord-.5)*2.; if(r>1.) discard; gl_FragColor=vec4(vec3(.62,.55,1.)*vB*(1.-r),1.); }`

// 保色相的亮度压缩：越亮越饱满，只有极亮处才泛白；再加轻微暗角
export const finishFrag = /* glsl */ `
uniform sampler2D tDiffuse; uniform float uExp; varying vec2 vUv;
void main(){
  vec3 c=max(texture2D(tDiffuse,vUv).rgb,0.); float m=max(max(c.r,c.g),max(c.b,1e-4));
  float k=1.-exp(-m*uExp); vec3 o=c/m*k; o=mix(o,vec3(k),smoothstep(1.3,7.,m)*.62);
  vec2 q=vUv-.5; o*=1.-dot(q,q)*.42; float g=fract(sin(dot(gl_FragCoord.xy,vec2(12.9898,78.233)))*43758.5453); gl_FragColor=vec4(o+(g-.5)/255.,1.);
}`
