// Dependency-free DQN worker. The environment is intentionally independent from canvas rendering.
const W=800,H=520,TAU=Math.PI*2,ACTIONS=10,STATE=14,MODEL_VERSION=2;
let online,target,buffer=[],episodes=0,wins=0,losses=0,epsilon=1,training=false,watch=false,liveTraining=false,requested=10000,speed=4,episodeRewards=[],history=[],stepCount=0;
const rand=(a,b)=>a+Math.random()*(b-a),clamp=(v,a,b)=>Math.max(a,Math.min(b,v)),norm=a=>Math.atan2(Math.sin(a),Math.cos(a));
function matrix(r,c,scale){return Array.from({length:r},()=>Array.from({length:c},()=>rand(-scale,scale)))}
function net(){return {w1:matrix(32,STATE,.18),b1:Array(32).fill(0),w2:matrix(32,32,.14),b2:Array(32).fill(0),w3:matrix(ACTIONS,32,.14),b3:Array(ACTIONS).fill(0)}}
function forward(n,s){let h=n.b1.map((b,i)=>Math.tanh(b+n.w1[i].reduce((v,w,j)=>v+w*s[j],0)));let h2=n.b2.map((b,i)=>Math.tanh(b+n.w2[i].reduce((v,w,j)=>v+w*h[j],0)));let o=n.b3.map((b,i)=>b+n.w3[i].reduce((v,w,j)=>v+w*h2[j],0));return {o,h,h2}}
function predict(n,s){return forward(n,s).o}
function copyNet(n){return JSON.parse(JSON.stringify(n))}
function act(s,explore=true){if(explore&&Math.random()<epsilon)return Math.floor(Math.random()*ACTIONS);let q=predict(online,s);return q.indexOf(Math.max(...q))}
function update(){if(buffer.length<64)return;const batch=Array.from({length:32},()=>buffer[Math.floor(Math.random()*buffer.length)]);for(const [s,a,r,ns,done] of batch){let f=forward(online,s),q=f.o[a],next=done?0:Math.max(...predict(target,ns)),err=clamp(q-(r+.97*next),-1,1);let lr=.0007;for(let j=0;j<32;j++)online.w3[a][j]-=lr*err*f.h2[j];online.b3[a]-=lr*err;let dh2=online.w3[a].map((w,j)=>err*w*(1-f.h2[j]*f.h2[j]));for(let i=0;i<32;i++){for(let j=0;j<32;j++)online.w2[i][j]-=lr*dh2[i]*f.h[j];online.b2[i]-=lr*dh2[i]}let dh=f.h.map((v,j)=>dh2.reduce((z,d,i)=>z+d*online.w2[i][j],0)*(1-v*v));for(let i=0;i<32;i++){for(let j=0;j<STATE;j++)online.w1[i][j]-=lr*dh[i]*s[j];online.b1[i]-=lr*dh[i]}}}
function walls(){const a=[];for(let i=0;i<120&&a.length<7;i++){const w=rand(48,88),h=rand(38,72),x=rand(90,710-w),y=rand(55,465-h);const nearSpawn=Math.hypot(x+w/2-105,y+h/2-260)<145||Math.hypot(x+w/2-695,y+h/2-260)<145;const overlaps=a.some(o=>x<o.x+o.w+42&&x+w+42>o.x&&y<o.y+o.h+42&&y+h+42>o.y);if(!nearSpawn&&!overlaps)a.push({x,y,w,h})}return a}
function delay(ms){return new Promise(resolve=>setTimeout(resolve,ms))}
function rectHit(x,y,r){return x<r.x+ r.w+13&&x>r.x-13&&y<r.y+r.h+13&&y>r.y-13}
function los(x1,y1,x2,y2,obs){let d=Math.hypot(x2-x1,y2-y1),n=Math.ceil(d/8);for(let i=1;i<n;i++){let x=x1+(x2-x1)*i/n,y=y1+(y2-y1)*i/n;if(obs.some(r=>x>r.x&&x<r.x+r.w&&y>r.y&&y<r.y+r.h))return false}return true}
function obs(s,e,ob){let dx=e.x-s.x,dy=e.y-s.y,d=Math.hypot(dx,dy),bearing=Math.atan2(dy,dx),hullBearing=norm(bearing-s.angle),gunBearing=norm(bearing-(s.angle+s.turret));return [Math.cos(s.angle),Math.sin(s.angle),Math.cos(s.turret),Math.sin(s.turret),Math.cos(hullBearing),Math.sin(hullBearing),Math.cos(gunBearing),Math.sin(gunBearing),clamp(d/700,0,1),s.hp/2,e.hp/2,s.vx/3,s.vy/3,los(s.x,s.y,e.x,e.y,ob)?1:0]}
function newTank(x,y){return{x,y,angle:rand(-Math.PI,Math.PI),turret:0,hp:2,vx:0,vy:0,cool:0,strafeDir:Math.random()<.5?-1:1,decisionTimer:0}}
async function simulate(emit,paced=false){let ob=walls(),p=newTank(105,260),e=newTank(695,260),bul=[],total=0,steps=0,done=false,terminal=0,episodeReward=0,lastSeen=null;
while(!done&&steps<1400){steps++;p.cool=Math.max(0,p.cool-1);e.cool=Math.max(0,e.cool-1);let s=obs(p,e,ob),a=act(s,true);let r=-.002;
if(a===1){p.vx+=Math.cos(p.angle)*.17;p.vy+=Math.sin(p.angle)*.17}else if(a===2){p.vx-=Math.cos(p.angle)*.12;p.vy-=Math.sin(p.angle)*.12}else if(a===3)p.angle-=.095;else if(a===4)p.angle+=.095;else if(a===5)p.turret-=.13;else if(a===6)p.turret+=.13;else if(a===8){p.angle-=.055;p.vx+=Math.cos(p.angle)*.12;p.vy+=Math.sin(p.angle)*.12}else if(a===9){p.angle+=.055;p.vx+=Math.cos(p.angle)*.12;p.vy+=Math.sin(p.angle)*.12}
if(a===7){const gunAngle=p.angle+p.turret,aimError=Math.abs(norm(Math.atan2(e.y-p.y,e.x-p.x)-gunAngle)),visible=los(p.x,p.y,e.x,e.y,ob);if(visible&&aimError<.24&&p.cool===0){bul.push({x:p.x+Math.cos(gunAngle)*19,y:p.y+Math.sin(gunAngle)*19,vx:Math.cos(gunAngle)*6,vy:Math.sin(gunAngle)*6,owner:0,life:110});p.cool=32}else r-=.018}
p.vx*=.91;p.vy*=.91;const oldPX=p.x,oldPY=p.y;p.x=clamp(p.x+p.vx,18,W-18);if(ob.some(o=>rectHit(p.x,p.y,o))){p.x=oldPX;p.vx=0;r-=.03}p.y=clamp(p.y+p.vy,18,H-18);if(ob.some(o=>rectHit(p.x,p.y,o))){p.y=oldPY;p.vy=0;r-=.03}
let dx=p.x-e.x,dy=p.y-e.y,d=Math.hypot(dx,dy),canSee=los(e.x,e.y,p.x,p.y,ob);
e.decisionTimer--;
if(e.decisionTimer<=0){e.strafeDir=Math.random()<.5?-1:1;e.decisionTimer=45+Math.floor(Math.random()*55)}
// Predict the learner's position when the shell arrives, rather than aiming at its current position.
const leadTime=clamp(d/6.4,0,24),aimX=p.x+p.vx*leadTime,aimY=p.y+p.vy*leadTime;
const aimAngle=Math.atan2(aimY-e.y,aimX-e.x);
let desiredX=0,desiredY=0;
// Keep an effective firing distance while continuously changing angle of approach.
const radialX=dx/(d||1),radialY=dy/(d||1),tangentX=-radialY*e.strafeDir,tangentY=radialX*e.strafeDir;
const radialWeight=d>285?1.0:d<175?-1.15:.12;
desiredX=radialX*radialWeight+tangentX*.92;
desiredY=radialY*radialWeight+tangentY*.92;
// Read incoming learner projectiles and dodge their predicted paths.
for(const b of bul){if(b.owner!==0)continue;const rx=e.x-b.x,ry=e.y-b.y,v2=b.vx*b.vx+b.vy*b.vy;if(v2<.01)continue;const t=clamp(-(rx*b.vx+ry*b.vy)/v2,0,20);const cx=rx+b.vx*t,cy=ry+b.vy*t,miss=Math.hypot(cx,cy);if(t>0.1&&miss<34){const side=(rx*b.vy-ry*b.vx)>=0?1:-1;desiredX+=(-b.vy/Math.sqrt(v2))*side*2.7;desiredY+=(b.vx/Math.sqrt(v2))*side*2.7}}
// Steer away from nearby walls before contact.
for(const o of ob){const nx=clamp(e.x,o.x-38,o.x+o.w+38),ny=clamp(e.y,o.y-38,o.y+o.h+38),wx=e.x-nx,wy=e.y-ny,wd=Math.hypot(wx,wy);if(wd<48&&wd>0){desiredX+=wx/wd*(48-wd)/18;desiredY+=wy/wd*(48-wd)/18}}
if(e.x<55)desiredX+=1.4;if(e.x>W-55)desiredX-=1.4;if(e.y<55)desiredY+=1.4;if(e.y>H-55)desiredY-=1.4;
const desiredLen=Math.hypot(desiredX,desiredY)||1;desiredX/=desiredLen;desiredY/=desiredLen;
const moveAngle=Math.atan2(desiredY,desiredX);e.angle=norm(e.angle+clamp(norm(moveAngle-e.angle),-.105,.105));
e.vx+=desiredX*.115;e.vy+=desiredY*.115;e.vx=clamp(e.vx,-2.35,2.35);e.vy=clamp(e.vy,-2.35,2.35);
// Turret rotation is independent of hull movement.
const relativeAim=norm(aimAngle-e.angle);e.turret=norm(e.turret+clamp(norm(relativeAim-e.turret),-.19,.19));
if(canSee&&Math.abs(norm(e.angle+e.turret-aimAngle))<.34&&e.cool===0&&d<640){
bul.push({x:e.x+Math.cos(e.angle+e.turret)*19,y:e.y+Math.sin(e.angle+e.turret)*19,vx:Math.cos(e.angle+e.turret)*7.2,vy:Math.sin(e.angle+e.turret)*7.2,owner:1,life:110});e.cool=18;
}
e.vx*=.94;e.vy*=.94;const oldEX=e.x,oldEY=e.y;e.x=clamp(e.x+e.vx,18,W-18);if(ob.some(o=>rectHit(e.x,e.y,o))){e.x=oldEX;e.vx=0;e.strafeDir*=-1}e.y=clamp(e.y+e.vy,18,H-18);if(ob.some(o=>rectHit(e.x,e.y,o))){e.y=oldEY;e.vy=0;e.strafeDir*=-1}
for(let i=bul.length-1;i>=0;i--){let b=bul[i];b.x+=b.vx;b.y+=b.vy;b.life=(b.life||110)-1;if(b.x<0||b.x>W||b.y<0||b.y>H||b.life<=0||ob.some(o=>b.x>o.x&&b.x<o.x+o.w&&b.y>o.y&&b.y<o.y+o.h)){if(b.owner===0)r-=.10;bul.splice(i,1);continue}let t=b.owner===0?e:p;if(Math.hypot(b.x-t.x,b.y-t.y)<15){t.hp--;bul.splice(i,1);if(b.owner===0)r+=1.2;else r-=1.5;if(t.hp<=0){done=true;terminal=b.owner===0?1:-1;break}}}
if(d<100&&los(p.x,p.y,e.x,e.y,ob))r+=.001;
let ns=obs(p,e,ob);if(done){r+=terminal===1?12:-12}else if(steps>=1400)r-=1;
buffer.push([s,a,r,ns,done]);if(buffer.length>14000)buffer.shift();episodeReward+=r;update();if(steps%500===0)target=copyNet(online);
if(emit&&steps%2===0)postMessage({type:"frame",frame:{p:{...p},e:{...e},bul:bul.map(b=>({...b})),ob,steps,episode:episodes+1}});
if(paced)await delay(24); }
episodes++;if(episodes%250===0)postMessage({type:'autosave',brain:{modelVersion:MODEL_VERSION,online,target,episodes,wins,losses,epsilon,history}});if(terminal===1)wins++;else losses++;epsilon=Math.max(.06,epsilon*.9994);episodeRewards.push(episodeReward);if(episodeRewards.length>100)episodeRewards.shift();history.push({win:terminal===1,reward:episodeReward});if(history.length>500)history.shift();return {reward:episodeReward,win:terminal===1,steps,epsilon}}
function stats(){let n=history.slice(-100),w=n.filter(x=>x.win).length;return{episodes,wins,losses,winRate:n.length?w/n.length:0,meanReward:episodeRewards.length?episodeRewards.reduce((a,b)=>a+b,0)/episodeRewards.length:0,epsilon,history:history.slice(-200)}}
async function loop(){if(!training)return;const count=liveTraining?1:[1,4,12,35,100][speed-1];for(let i=0;i<count&&training&&episodes<requested;i++)await simulate(liveTraining,liveTraining);postMessage({type:"stats",stats:stats()});if(episodes>=requested){training=false;postMessage({type:"stopped",reason:"complete"})}else setTimeout(loop,0)}
onmessage=e=>{let m=e.data;if(m.type==="start"){if(!online)online=net();if(!target)target=copyNet(online);requested=episodes+m.episodes;speed=m.speed;liveTraining=!!m.live;training=true;watch=false;loop()}if(m.type==="stop"){training=false;postMessage({type:"stopped",reason:"user"})}if(m.type==="watch"){if(!online)online=net();watch=true;training=false;liveTraining=false;simulate(true,true).then(r=>postMessage({type:"watchDone",result:r,stats:stats()}))}if(m.type==="save"){postMessage({type:"brain",brain:{online,target,episodes,wins,losses,epsilon,history}})}if(m.type==="load"){let b=m.brain;if(b&&b.online&&b.modelVersion===MODEL_VERSION&&b.online.w1?.[0]?.length===STATE){online=b.online;target=b.target||copyNet(online);episodes=b.episodes||0;wins=b.wins||0;losses=b.losses||0;epsilon=b.epsilon??1;history=b.history||[];episodeRewards=history.map(x=>x.reward||0);buffer=[];postMessage({type:"stats",stats:stats()});postMessage({type:"loaded"})}else{online=net();target=copyNet(online);buffer=[];episodes=wins=losses=0;epsilon=1;history=[];episodeRewards=[];postMessage({type:"modelReset",message:"Legacy brain discarded: previous version had automatic aiming.",brain:{modelVersion:MODEL_VERSION,online,target,episodes,wins,losses,epsilon,history}});postMessage({type:"stats",stats:stats()})}}if(m.type==="reset"){training=false;online=net();target=copyNet(online);buffer=[];episodes=wins=losses=0;epsilon=1;history=[];episodeRewards=[];postMessage({type:"stats",stats:stats()});postMessage({type:"resetDone"})}}
