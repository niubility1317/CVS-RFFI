const pg=D.pagr;let ps=0,pi=0,stage=0;
function pgDraw(){
let m=pg[ps],w=m.waves.map(a=>a[pi]),[y,i,o,b,e,f,z,d1,d2]=w,N=y.length; $('pgN').max=N-1;let k=val('pgN');txt('pgNV',k);
let t=m.trace.map(u=>u.map(a=>a[pi][k])),one=m.trace[0][0][pi];
let from=[y,i,o,one,b][stage],to=[i,o,one,b,z][stage],begin=clamp(k-24,0,N-49),xx=n=>22+(n-begin)*10,mm=Math.max(.01,...[from,to].flatMap(a=>a.slice(begin,begin+49).map(Math.abs))),yy=a=>105-a*87/mm;
let plot=L(20,105,504,105)+L(xx(k),6,xx(k),198,green,1,'3 3');
[from,to].forEach((a,j)=>{plot+=path(range(49).map(r=>[xx(r+begin),yy(a[r+begin])]),j?orange:blue,j?2:3)+C(xx(k),yy(a[k]),4,j?orange:blue)});
put('pgWave',svg(524,228,plot+S(22,216,begin)+S(502,216,begin+48)+S(262,216,'采样点编号'),'本步输入和输出的局部波形'));
let rows=[],tip='',v=x=>fmt(x,6),sign=x=>sg(x,6);
let [pre,shift,head,local,aligned,prior,tr,ta]=m.extra.map(x=>x[pi][k]);
if(!stage){tip='左移概率 p = '+fmt(m.p,7)+'。初估等于移位混合值加两项修正。';rows=[['接收 y[n]',v(y[k])],['预处理 s[n]',v(pre)],['移位混合 Sₚ(s)',v(shift)],['定时修正 c',sign(head)],['对齐后的局部修正 Sₚ(δ)',sign(local)],['初估 i',v(i[k])]]}
if(stage===1){tip='初估加三项修正得到 o。两路分别滤波，只有观测差值另加频域补偿。';rows=[['参考差值 r − i',v(prior-i[k])],['观测差值 a − i',v(aligned-i[k])],['初估 i',v(i[k])],['参考差值的时域修正',sign(tr)],['观测差值的时域修正',sign(ta)],['观测差值的频域补偿',sign(d2[k]-ta)],['校正输出 o',v(o[k])]]}
if(stage===2||stage===3){let r=stage-2,prev=r?t[0]:[o[k],0,0],a=t[r];tip='第 '+(r+1)+' 轮用'+(r?'上一轮的主干':'观测校正 o')+'重新计算。主干和两条残差分别累加。';
rows=['主干 z','残差 e₁','残差 e₂'].map((s,j)=>[s,v(prev[j]),sign(a[j]-prev[j]),v(a[j])]);}
let hdr=stage===2||stage===3?['分量','本轮开始','本轮增加','本轮结束']:['读取或计算','当前值'];
if(stage===4){let dirs=[o[k]-i[k],b[k]-o[k],e[k],f[k]],contr=dirs.map((x,j)=>x*m.g[j]);hdr=['方向','方向值','增益','实际贡献'];rows=dirs.map((x,j)=>[dNames[j],sign(x),v(m.g[j]),sign(contr[j])]);tip='初估 i = '+v(i[k])+' 出发，四项修正之和为 '+sign(sum(contr))+'，得到 '+v(i[k]+sum(contr))+'。冻结模型输出为 '+v(z[k])+'。蓝线是主干 b，橙线是最终输出。'}
put('pgCalc',table(hdr,rows,-1,true));put('pgTip','<b>第 '+k+' 点的 '+(pi?'Q':'I')+' 分量</b>　'+tip);
$('pgBack').disabled=stage===0;$('pgGo').disabled=stage===4;$('pgPrev').disabled=k===0;$('pgNext').disabled=k===N-1}
function pgn(n){$('pgN').value=n;pgDraw()}
choices('pgSide',['WiSig 长度 · 256 点','LoRa 长度 · 8,192 点'],i=>{ps=i;pgn(42)});choices('pgIQ',['I 实部','Q 虚部'],i=>{pi=i;pgDraw()});
choices('pgStages',['时间对齐','观测校正','第 1 轮','第 2 轮','最终融合'],i=>{stage=i;pgDraw()});
$('pgN').oninput=pgDraw;$('pgTail').onclick=()=>pgn(+ $('pgN').max-8);$('pgStart').onclick=()=>pgn(42);$('pgPrev').onclick=()=>pgn(val('pgN')-1);$('pgNext').onclick=()=>pgn(val('pgN')+1);
$('pgBack').onclick=()=>$('pgStages').children[stage-1].click();$('pgGo').onclick=()=>$('pgStages').children[stage+1].click();
$('pgWave').onclick=e=>{let r=$('pgWave').querySelector('svg').getBoundingClientRect();pgn(clamp(val('pgN')-24,0,+$('pgN').max-48)+clamp(Math.round(((e.clientX-r.left)/r.width*524-22)/10),0,48))};
let al=0;
function align(){let m=pg[al],y=m.waves[0][0],n=y.length;$('alignN').max=n-1;let j=val('alignN'),p=m.p,a=y[j],b=y[j+24]??0;txt('alignV',j);
put('alignOut','移位概率 p = <b>'+fmt(p,7)+'</b>。第 '+j+' 点的 I 为 '+fmt(a,5)+'，第 '+(j+24)+' 点'+(j+24<n?'的 I 为 '+fmt(b,5):'越界，补为 0')+'。<br>对齐值 = '+fmt(1-p,6)+' × ('+fmt(a,5)+') + '+fmt(p,6)+' × ('+fmt(b,5)+') = <b>'+fmt(a*(1-p)+b*p,6)+'</b>。<br>有效权重为 '+fmt(j+24<n?1:1-p,6)+'。'+(al?'这个合成长包实际加了 24 点延迟，模型给移位的概率却很低，说明它可能判断错误。':'这个合成短窗里，两种候选都占有一定权重。'))}
choices('alignMode',['WiSig 长度','LoRa 长度'],i=>{al=i;$('alignN').value=42;align()});$('alignN').oninput=align;$('alignMid').onclick=()=>{$('alignN').value=42;align()};$('alignTail').onclick=()=>{$('alignN').value=+$('alignN').max-8;align()};
let sideA=0,roundA=0,axisA=0;
function att(){let head=$('attHead').selectedIndex,pair=$('attPair').selectedIndex,r=pg[sideA].at[roundA*4+pair*2+axisA],mat=r.scores[head],v=r.values[head];$('attQuery').max=mat.length;let n=val('attQuery')-1,s=mat[n],weights=s.map(x=>Math.exp(x-Math.max(...s))),w=weights.map(x=>x/sum(weights)),top=w.indexOf(Math.max(...w)),vals=w.map((x,i)=>x*v[i]);txt('attQ',n+1);
put('attRead','当前查询比较 '+w.length+' 个'+(axisA?'周期内位置':'重复周期')+'。权重最大的是第 <b>'+(top+1)+'</b> 项，占 '+pct(100*w[top])+'。');
put('attMap',w.map((x,i)=>'<button style="background:linear-gradient(to top,#d3eeea '+(x/w[top]*100)+'%,white 0)" aria-label="参考项 '+(i+1)+'">'+(i+1)+'<br>'+fmt(x*100,1)+'%</button>').join(''));
function detail(i){[...$('attMap').children].forEach((b,k)=>b.setAttribute('aria-pressed',i===k));put('attNum','第 '+(i+1)+' 项的匹配分数为 '+fmt(s[i],4)+'。归一化后权重为 '+fmt(w[i],5)+'，乘以值分量 '+fmt(v[i],5)+'，得到贡献 <b>'+sg(vals[i],5)+'</b>。<br>把全部 '+w.length+' 项的贡献相加，这个头在该分量上的输出为 <b>'+fmt(sum(vals),5)+'</b>。')}
[...$('attMap').children].forEach((b,i)=>b.onclick=()=>detail(i));detail(top)}
choices('attSide',['WiSig 长度','LoRa 长度'],i=>{sideA=i;att()});choices('attRound',['第 1 轮','第 2 轮'],i=>{roundA=i;att()});choices('attAxis',['跨周期','周期内'],i=>{axisA=i;att()});bind(['attPair','attHead','attQuery'],att);
let gSide=0,gDir=0;
function readout(){let m=pg[gSide],v=m.x,w=m.w[gDir],j=val('pgFeature')-1;txt('pgFeatureV',j+1);
let names=['隐藏特征','对数强度','方向相关','移位概率'],group=i=>i<64?0:i<68?1:i<74?2:3,parts=range(4).map(k=>sum(v.map((x,i)=>group(i)===k?x*w[i]:0)));
let raw=m.raw[gDir];put('pgTerms',table(['来源','贡献和'],[...parts.map((x,i)=>[names[i],sg(x,6)]),['偏置',sg(m.bias[gDir],6)],['线性层输出',sg(raw,6)]],5,true));put('pgFeatureRead','第 '+(j+1)+' 项属于'+names[group(j)]+'。输入 '+fmt(v[j],6)+' × 权重 '+fmt(w[j],6)+' = '+sg(v[j]*w[j],6)+'。');
put('pgGainResult','将 '+fmt(raw,5)+' 限制在 ±0.6 内，得到 '+fmt(clamp(raw,-.6,.6),5)+'。<br>基准 '+fmt(basis[gDir])+' + 0.25 × ('+fmt(clamp(raw,-.6,.6),5)+') = <b>'+fmt(m.g[gDir],6)+'</b>。'+(Math.abs(raw)>.6?'这个输出已经触及限制，再往同方向增大也不会改变增益。':'这个输出位于限制范围内。'))}
choices('pgGainSide',['WiSig 长度','LoRa 长度'],i=>{gSide=i;readout()});choices('pgGainDir',['g₁','g₂','g₃','g₄'],i=>{gDir=i;readout()});$('pgFeature').oninput=readout;
bind(['ridgeDemo'],()=>{let a=val('ridgeDemo')/100,w=2/(4+a);txt('ridgeV',fmt(a));put('ridgeRead','拟合系数 w = 2 / (4 + '+fmt(a)+') = <b>'+fmt(w,4)+'</b>。预测修正 2w = '+fmt(2*w,4)+'，与目标 1 相差 '+fmt(1-2*w,4)+'。<br>拟合误差平方 '+fmt((2*w-1)**2,4)+'，系数惩罚 '+fmt(a*w*w,4)+'。')});


{
let side=0,axis=0;
const checks=['whyR','whyA','whyC'].map(id=>$(id));
function drawWhy(){
 const m=pg[side], w=m.waves.map(a=>a[axis]), n=val('whyN');
 const i=w[1][n],o=w[2][n],tr=m.extra[6][axis][n],ta=m.extra[7][axis][n];
 const terms=[tr,ta,w[8][n]-ta],take=terms.map((v,j)=>checks[j].checked?v:0);
 const cur=i+sum(take),diff=cur-o;
 txt('whyV',n);
 put('whyTable',table(['修正项','模型计算','本次加回'],terms.map((v,j)=>[['参考时域','观测时域','观测频域'][j],sg(v,6),sg(take[j],6)]),-1,true));
 let explain=take.some(v=>v>0)&&take.some(v=>v<0)?'修正方向相反，部分抵消。':take.filter(v=>v!==0).length>1?'所选修正同向叠加。':take.some(v=>v!==0)?'仅保留一项修正。':'没有加回修正，输出等于初估。';
 put('whyRead','第 '+n+' 点的 '+(axis?'Q':'I')+' 分量　'+explain+'<br>初估 '+fmt(i,6)+'，净修正 '+sg(sum(take),6)+'，得到 <b>'+fmt(cur,6)+'</b>。<br>完整校正 '+fmt(o,6)+'，当前与它相差 '+sg(Math.abs(diff)<5e-7?0:diff,6)+'。');
}
choices('whySide',['WiSig 长度','LoRa 长度'],j=>{side=j;$('whyN').max=pg[j].waves[0][0].length-1;drawWhy()});
choices('whyIQ',['I 分量','Q 分量'],j=>{axis=j;drawWhy()});
$('whyN').oninput=drawWhy;checks.forEach(x=>x.onchange=drawWhy);
$('whyReset').onclick=()=>{checks.forEach(x=>x.checked=true);$('whyN').value=42;$('whySide').children[0].click();$('whyIQ').children[0].click()};
}

{
let side=0,axis=0,mode=0;
const data=D.pretrace;
function drawPre(){
 const n=val('preN'),a=data[side].map(u=>u[axis][n]),[y,d,e,f,l,c,r,u,q,s]=a;
 txt('preV',n);
 let fmt6=v=>fmt(v,6), signed=v=>sg(v,6);
 put('preRows',table(['处理步骤','起点','加回量','结果'],[['频域',y,f],['相邻点',f,u],['重复周期',u,s]].map(([name,x,z])=>[name,fmt6(x),signed(z-x),fmt6(z)]),mode,true));
 const sample=(k)=>k<0||k>=data[side][0][0].length?'边界补零':'第 '+k+' 点';
 let tips=['64 点窗给出 '+signed(d)+'，256 点窗给出 '+signed(e)+'。两路加起来除以 2，得到 '+signed(f-y)+'。',sample(n-1)+'贡献 '+signed(l)+'，'+sample(n)+'贡献 '+signed(c)+'，'+sample(n+1)+'贡献 '+signed(r)+'。三项已计入 0.1，合计 '+signed(u-f)+'。','周期参考为 '+fmt6(q)+'，减去当前估计 '+fmt6(u)+'，差值为 '+signed(q-u)+'。结合左右邻点的差值滤波后，实际修正为 '+signed(s-u)+'。'];
 put('preExplain','<b>第 '+n+' 点 · '+(axis?'Q':'I')+' 分量</b>　'+tips[mode]+'<br>本步结果 = '+fmt6([y,f,u][mode])+' '+signed([f-y,u-f,s-u][mode])+' = <b>'+fmt6([f,u,s][mode])+'</b>。');
}
choices('preSide',['WiSig 长度','LoRa 长度'],i=>{side=i;$('preN').max=data[i][0][0].length-1;drawPre()});
choices('preIQ',['I 分量','Q 分量'],i=>{axis=i;drawPre()});
choices('preStep',['看双窗平均','看三个点的贡献','看周期差值'],i=>{mode=i;drawPre()});
$('preN').oninput=drawPre;
$('preReset').onclick=()=>{$('preN').value=42;for(let id of ['preSide','preIQ','preStep'])$(id).children[0].click()};
}
