function fig_all_matlab(datafile,outdir,which)
% Figs. 1-5 of the article (W18_6), all drawn in MATLAB from one data file.
% Data : 04_runs/EAG_W18_6_matlab/figdata.mat (written by 80_w18_6_matlab_export.py; no value is changed here)
% Output: 04_runs/EAG_W18_6_matlab/figures/*.pdf (vector), *.png (600 dpi), *.svg, *.fig, *.csv (plotted values)
% Run  : matlab -batch "cd('D:/Tuan/EIT/Deeplearning/EIT_EAG/03_scripts'); fig_all_matlab"        No toolbox is needed.
%         fig_all_matlab([],[],[3 5]) redraws only Figs. 3 and 5.
here=fileparts(mfilename('fullpath')); run0=fullfile(fileparts(here),'04_runs','EAG_W18_6_matlab');
if nargin<1||isempty(datafile), datafile=fullfile(run0,'figdata.mat'); end
if nargin<3, which=1:5; end
if nargin<2||isempty(outdir), outdir=fullfile(run0,'figures'); end
if ~exist(outdir,'dir'), mkdir(outdir); end
D=load(datafile); global OUT FONT; OUT=outdir; FONT='Arial';
if exist('OCTAVE_VERSION','builtin'), FONT='Liberation Sans'; elseif ~any(strcmpi(listfonts,'Arial')), error('Arial is not installed'); end
F={@fig1,@fig2,@fig3,@fig4,@fig5}; for k=which, F{k}(D.(sprintf('f%d',k))); end
fprintf('FIGURES_DONE  %d figures in %s\n',numel(which),outdir);
end

% ------------------------------------------------------------ Fig. 1: electrode roles and information loss
function fig1(d)
W=3.5; H=2.9; [f,o]=newfig(W,H); C={[.043 .361 .678],[.561 .765 .961],[1 1 1]}; g=[.42 .45 .50];
c0=[.90 2.13]; r=.565; t=linspace(0,2*pi,241); plot(o,c0(1)+r*cos(t),c0(2)+r*sin(t),'-','Color',g,'LineWidth',.9);
for e=1:32
    a=pi/2+(e-1)*2*pi/32; k=d.role(e); if k==1, m='s'; s=6.5; else, m='o'; s=4.9; end
    plot(o,c0(1)+r*cos(a),c0(2)+r*sin(a),m,'MarkerSize',s,'MarkerFaceColor',C{k},'MarkerEdgeColor','k','LineWidth',.6);
    if mod(e,4)==1, tx(o,c0(1)+1.27*r*cos(a),c0(2)+1.27*r*sin(a),sprintf('%d',e),7.5,'center','middle'); end
end
a=linspace(1.25,1.95,30); q=.60*r; plot(o,c0(1)+q*cos(a),c0(2)+q*sin(a),'k-','LineWidth',.8); arrow(o,c0+q*[cos(a(end)) sin(a(end))],[-sin(a(end)) cos(a(end))],.065);
x=1.86; y=2.53; tx(o,x-.06,y,'Electrode role / loss pattern',7.5,'left','middle'); L={'Injecting, common sink','Injecting, other','Measuring only','Adjacent pair ({\ite}, {\ite}+1) lost'};
for i=1:4
    v=y-.185*i;
    if i<4, if i==1, m='s'; s=6.5; else, m='o'; s=4.9; end, plot(o,x+.12,v,m,'MarkerSize',s,'MarkerFaceColor',C{i},'MarkerEdgeColor','k','LineWidth',.6);
    else, dline(o,x+[-.03 .27],[v v],'--','k',.8); plot(o,x+.12,v,'kx','MarkerSize',5,'LineWidth',1); end
    tx(o,x+.31,v,L{i},7.5,'left','middle');
end
P=[.44 .38 3.02 .94]; xl=[.3 33]; yl=[0 46]; b=ax(f,P,xl,yl); hgrid(b,[20 40],xl);
for e=1:32
    k=d.role(e); x1=d.electrode(e)-.36; x2=x1+.72; h=d.oed(e); patch('Parent',b,'XData',[x1 x2 x2 x1],'YData',[0 0 h h],'FaceColor',C{k},'EdgeColor','k','LineWidth',.5);
    if k==1, hatch(b,[x1 x2 0 h],P(3)/diff(xl),P(4)/diff(yl),.055); end
end
dline(b,d.pair+.5,d.pair_oed,'--','k',.8); plot(b,d.pair+.5,d.pair_oed,'kx','MarkerSize',4.6,'LineWidth',1);
ticks(b,'X',[1:4:29 32],{}); ticks(b,'Y',[0 20 40],{});
tx(o,P(1)+P(3)/2,.09,'Electrode index {\ite} (counterclockwise)',8,'center','middle'); ty(o,.13,P(2)+P(4)/2,'OED_{\itD} (nats)',8);
panel(o,.02,H-.09,'(a)'); panel(o,.02,1.47,'(b)');
csv('fig01_protocol','electrode,role(1 sink;2 other;3 measuring),OED_D_single,pair_first_electrode,OED_D_pair',[d.electrode(:) d.role(:) d.oed(:) d.pair(:) d.pair_oed(:)]); save_all(f,W,H,'fig01_protocol');
end

% ------------------------------------------------------------ Fig. 2: 16-electrode tanks
function fig2(d)
W=3.5; H=4.05; [f,o]=newfig(W,H); T={'All electrodes','3 lost, near left','3 lost, top'}; Rw={'Two metals','Two acrylic','Acrylic + metal'}; cm=rdbu(256); t=linspace(0,2*pi,241); n=256; q=linspace(-8,8,n); [X,Y]=meshgrid(q,q); disk=X.^2+Y.^2<=64;
gx=-7.875:.25:7.875; ix=round((d.px(:,1)+7.875)/.25)+1; iy=round((d.px(:,2)+7.875)/.25)+1;
for i=1:3
    for j=1:3
        P=[.29+(j-1)*1.075 H-.19-i*.885 .99 .86]; s=P(4)/19.2; w=19.2*s; a=ax(f,[P(1)+(P(3)-w)/2 P(2) w P(4)],[-9.6 9.6],[-9.6 9.6]); axis(a,'off');
        J=nan(64); J(sub2ind([64 64],iy,ix))=squeeze(d.val(i,j,:))/d.vmax(i); J=fillnan(J); V=interp2(gx,gx',J,min(max(X,gx(1)),gx(end)),min(max(Y,gx(1)),gx(end)),'linear'); V(~disk)=0;
        image('Parent',a,'XData',q([1 end]),'YData',q([1 end]),'CData',rgb(V,cm)); plot(a,8*cos(t),8*sin(t),'k-','LineWidth',.6);
        for k=1:2
            c=squeeze(d.true_xy(i,k,:));             u=t; if d.is_acrylic(i,k), u(mod(t*8/(2*pi),1)>.62)=NaN; end, plot(a,c(1)+cos(u),c(2)+sin(u),'k-','LineWidth',.8); z=squeeze(d.est_xy(i,j,k,:)); plot(a,z(1),z(2),'k+','MarkerSize',5.5,'LineWidth',.9);
        end
        for e=0:15
            u=pi/2-2*pi*e/16;
            if d.lost(j,e+1), plot(a,8.75*cos(u),8.75*sin(u),'kx','MarkerSize',5,'LineWidth',1.1); else, plot(a,8.75*cos(u),8.75*sin(u),'s','MarkerSize',2,'MarkerFaceColor',[.6 .6 .6],'MarkerEdgeColor','k','LineWidth',.3); end
        end
        if i==1, tx(o,P(1)+P(3)/2,H-.09,T{j},8,'center','middle'); end
    end
    yc=H-.19-i*.885+.43; ty(o,.10,yc,Rw{i},8); panel(o,.22,yc+.40,sprintf('(%s)',char('a'+i-1)));
end
A=[.45 .41 1.28 .72]; B=[2.13 .41 1.32 .72]; K={'1|1','2|2','3|3','4|4'}; Q={'Tank A|3','Tank A, network|3','KIT4|3','Deng|3'};
S1={[0 .447 .698],'o','-',1;[.835 .369 0],'s','--',1;[0 .62 .451],'^','-.',1;[0 0 0],'d',':',1}; S2={[0 .62 .451],'^','-.',1;[0 .447 .698],'^',':',0;[.498 .235 .553],'v','-',0;[.35 .35 .35],'o','--',0};
for p=1:2
    if p==1, P=A; N=K; S=S1; else, P=B; N=Q; S=S2; end
    a=ax(f,P,[-.35 4.35],[-3 42]); plot(a,[-.35 4.35],[0 0],'-','Color',[.6 .6 .6],'LineWidth',.5);
    for k=1:4, m=find(strcmp(d.series(:),N{k})); assert(numel(m)==5); x=d.bin(m)+(k-2.5)*.11; dline(a,x,d.mean(m),S{k,3},S{k,1},1); ebar(a,x,d.mean(m),d.lo(m),d.hi(m),S{k,1},.05,.7); mark(a,x,d.mean(m),S{k,2},S{k,1},S{k,4},3.9); end
    ticks(a,'X',0:4,{[uc(8804) '1'],['1' uc(8211) '2'],['2' uc(8211) '3'],['3' uc(8211) '4'],[uc(8805) '4']}); ticks(a,'Y',0:10:30,{});
end
ty(o,.13,.68,'Added error (mm)',8); tx(o,W/2+.1,.10,'Steps from object to nearest lost electrode',8,'center','middle');
tx(o,1.13,1.135,'Lost electrodes',7.5,'center','middle'); for k=1:4, x=.79+.49*mod(k-1,2); y=1.02-.115*floor((k-1)/2); key(o,x,y,S1(k,:),.28,3.9); tx(o,x+.33,y,sprintf('%d',k),7.5,'left','middle'); end
G={'Tank A','Tank A, network','KIT4','Deng'}; tx(o,2.96,1.135,'Three lost electrodes',7.5,'center','middle'); for k=1:4, y=1.135-.112*k; key(o,2.39,y,S2(k,:),.28,3.9); tx(o,2.71,y,G{k},7.5,'left','middle'); end
panel(o,.22,1.17,'(d)'); panel(o,1.74,1.17,'(e)');
fid=fopen_out('fig02_tanks'); fprintf(fid,'series,n_lost,distance_bin,mean_mm,lo95,hi95\n'); for i=1:numel(d.bin), z=strsplit(d.series{i},'|'); fprintf(fid,'"%s",%s,%d,%.6f,%.6f,%.6f\n',z{1},z{2},d.bin(i),d.mean(i),d.lo(i),d.hi(i)); end, fclose(fid); save_all(f,W,H,'fig02_tanks');
end

% ------------------------------------------------------------ Fig. 3: KTC score against the number of lost electrodes
function fig3(d)
W=3.5; H=2.75; [f,o]=newfig(W,H); M={'S-CA','GA','S-B','classical','TV','LC'}; N={'Main network','Gain perturbation','No perturbation','Linearized','TV','Level-conditioned'};
S={[.043 .361 .678],'o','-',1;[.42 .45 .50],'^',':',1;[.71 .47 .118],'s','--',1;[.722 .231 .231],'d','-.',1;[.067 .094 .153],'p','---',1;[.075 .478 .384],'v','-..',1}; F={'CR','DP'}; Tt={'(a) Contiguous and random loss (used in training)','(b) Dispersed and paired loss (not used in training)'}; Y=[1.41 .385]; xl=[1.3 12.7];
for p=1:2
    P=[.44 Y(p) 3.02 .79]; a=ax(f,P,xl,[0 .8]); hgrid(a,.2:.2:.8,xl);
    for k=1:6, m=find(strcmp(d.model(:),M{k})&strcmp(d.families(:),F{p})); assert(numel(m)==6); x=d.n_lost(m)+(k-3.5)*.17; dline(a,x,d.mean(m),S{k,3},S{k,1},1.1); ebar(a,x,d.mean(m),d.lo(m),d.hi(m),S{k,1},0,.75); end
    for k=1:6, m=find(strcmp(d.model(:),M{k})&strcmp(d.families(:),F{p})); mark(a,d.n_lost(m)+(k-3.5)*.17,d.mean(m),S{k,2},S{k,1},1,4.2+.9*(k==5)); end
    ticks(a,'Y',0:.2:.8,{'0.0','0.2','0.4','0.6','0.8'}); if p==1, ticks(a,'X',2:2:12,repmat({''},1,6)); else, ticks(a,'X',2:2:12,{}); end
    ty(o,.13,Y(p)+.395,'KTC score',8); text(P(1),Y(p)+.88,Tt{p},'Color','k','Parent',o,'FontName',fnt(),'FontSize',7.5,'FontWeight','bold','VerticalAlignment','middle');
end
for k=1:6, x=.70+1.33*floor((k-1)/3); y=2.66-.115*mod(k-1,3); key(o,x,y,S(k,:),.34,4.2+.9*(k==5)); tx(o,x+.40,y,N{k},7.5,'left','middle'); end
tx(o,1.95,.105,'Number of lost electrodes {\itn}_L',8,'center','middle');
fid=fopen_out('fig03_masks'); fprintf(fid,'model,families,n_lost,mean,lo95,hi95\n'); for i=1:numel(d.n_lost), fprintf(fid,'%s,%s,%d,%.6f,%.6f,%.6f\n',d.model{i},d.families{i},d.n_lost(i),d.mean(i),d.lo(i),d.hi(i)); end, fclose(fid); save_all(f,W,H,'fig03_masks');
end

% ------------------------------------------------------------ Fig. 4: reconstructions
function fig4(d)
W=3.5; H=2.85; [f,o]=newfig(W,H); w=.455; gp=.05; x0=.43; top=2.68; pt=.565; t=linspace(0,2*pi,361); c1=[.06 .28 .53]; c2=[.72 .10 .10]; s=linspace(0,1,128)'; cm=[c1+s*(1-c1);1+s*(c2-1)];
T={'L1 P1','L4 P1','L7 P1','L1 P3','Dispersed','Paired'}; Rw={{'Ground','truth'},{'Linearized'},{'No per-','turbation'},{'Main','network'}}; e1=1-1/256;
for c=1:6
    l=x0+(c-1)*(w+gp); tx(o,l+w/2,top+.085,T{c},7.5,'center','middle');
    for r=1:4
        b=top-w-(r-1)*pt; a=ax(f,[l b w w],[-1.13 1.13],[-1.13 1.13]); axis(a,'off'); V=double(squeeze(d.images(r,c,:,:))); V=V(end:-1:1,:);
        image('Parent',a,'XData',[-e1 e1],'YData',[-e1 e1],'CData',rgb(V,cm)); plot(a,cos(t),sin(t),'k-','LineWidth',.6);
        if r==1, for e=find(d.lost(c,:)>0)-1, u=pi/2+2*pi*e/32; plot(a,[1 1.12]*cos(u),[1 1.12]*sin(u),'k-','LineWidth',1.1); end
        else, tx(o,l+w/2,b-.05,sprintf('%.2f',d.score(r-1,c)),7.5,'center','middle'); end
    end
end
for r=1:4, y=top-w/2-(r-1)*pt; q=Rw{r}; if numel(q)==1, ty(o,.20,y,q{1},8); else, ty(o,.14,y,q{1},8); ty(o,.27,y,q{2},8); end, end
a=ax(f,[.94 .31 1.9 .065],[-1 1],[0 1]); image('Parent',a,'XData',[-1 1],'YData',[.25 .75],'CData',rgb(repmat(linspace(-1,1,256),2,1),cm)); plot(a,[-1 1 1 -1 -1],[0 0 1 1 0],'k-','LineWidth',.5); axis(a,'off');
for v=[-1 0 1], x=.94+1.9*(v+1)/2; plot(o,[x x],[.31 .285],'k-','LineWidth',.6); tx(o,x,.225,strrep(sprintf('%d',v),'-',uc(8722)),7.5,'center','middle'); end
tx(o,1.89,.09,'Normalized change / probability difference',8,'center','middle');
fid=fopen_out('fig04_gallery'); fprintf(fid,'row,L1P1,L4P1,L7P1,L1P3,Dispersed,Paired\n'); N={'Linearized','No perturbation','Main network'}; for r=1:3, fprintf(fid,'KTC score %s',N{r}); fprintf(fid,',%.6f',d.score(r,:)); fprintf(fid,'\n'); end, fclose(fid); save_all(f,W,H,'fig04_gallery');
end

% ------------------------------------------------------------ Fig. 5: gain between reference and object frames
function fig5(d)
W=3.5; H=3.25; [f,o]=newfig(W,H); g=[.42 .45 .50]; bl=[.043 .361 .678]; br=[.71 .47 .118]; mi=uc(8722);
P=[.49 2.03 2.96 1.18]; x=d.x(:); Y=[d.first(:) d.second(:) d.far(:)]; lo=floor(min([x;Y(:)]))-.5; hi=ceil(max([x;Y(:)]))+.5; xl=[min(x)-.7 max(x)+.7]; yl=[lo 9.5]; a=ax(f,P,xl,yl); hgrid(a,[-5 0 5],xl); vgrid(a,-8:2:0,[lo 5.6]);
dline(a,[max(lo,xl(1)) xl(2)],[max(lo,xl(1)) xl(2)],'--','k',.9); mark(a,x,Y(:,3),'^',g,0,4.2); mark(a,x,Y(:,2),'s',br,0,4.4); mark(a,x,Y(:,1),'o',bl,1,3.4);
ticks(a,'X',-8:2:0,{[mi '8'],[mi '6'],[mi '4'],[mi '2'],'0'}); ticks(a,'Y',[-5 0 5],{[mi '5'],'0','5'}); tx(o,P(1)+P(3)/2,1.755,'Residual of on-current channels (%)',8,'center','middle'); ty(o,.15,P(2)+P(4)/2,'Residual (%)',8);
N={'First neighbor','Second neighbor','Far'}; for k=1:3, q=corrcoef(x,Y(:,k)); N{k}=sprintf('%s ({\\itr} = %.3f)',N{k},q(1,2)); end
y1=3.15; y2=3.025; plot(o,.60,y1,'o','MarkerSize',3.4,'MarkerFaceColor',bl,'MarkerEdgeColor',bl); tx(o,.69,y1,N{1},7.5,'left','middle'); plot(o,.60,y2,'s','MarkerSize',4.4,'MarkerFaceColor','w','MarkerEdgeColor',br,'LineWidth',.85); tx(o,.69,y2,N{2},7.5,'left','middle');
plot(o,2.27,y1,'^','MarkerSize',4.2,'MarkerFaceColor','w','MarkerEdgeColor',g,'LineWidth',.85); tx(o,2.43,y1,N{3},7.5,'left','middle'); dline(o,[2.16 2.38],[y2 y2],'--','k',.9); tx(o,2.43,y2,'Equal residuals',7.5,'left','middle');
P=[1.38 .39 2.07 1.07]; L={['Main ' mi ' linearized'],['Gain ' mi ' no perturb.'],['Gain ' mi ' main'],['Gain+on-curr. ' mi ' gain'],['Gain+amplitude ' mi ' gain'],['No mask ' mi ' main']}; xl=[-.065 .176]; yl=[-.5 5.5]; b=ax(f,P,xl,yl); vgrid(b,-.05:.05:.15,yl); plot(b,[0 0],yl,'-','Color',[.09 .125 .2],'LineWidth',.9);
for i=1:6, for s=1:2, c=squeeze(d.contrast(s,i,:)); y=6-i-(2*s-3)*.17; if s==1, q=bl; else, q=br; end, plot(b,c(2:3),[y y],'-','Color',q,'LineWidth',1.1); for z=2:3, plot(b,[c(z) c(z)],y+[-.12 .12],'-','Color',q,'LineWidth',1.1); end, if s==1, mark(b,c(1),y,'o',q,1,4.2); else, mark(b,c(1),y,'s',q,0,4.4); end, end, tx(o,P(1)-.06,P(2)+P(4)*(6-i+.5)/6,L{i},7.5,'right','middle'); end
ticks(b,'X',-.05:.05:.15,{[mi '0.05'],'0.00','0.05','0.10','0.15'}); set(b,'YTick',[]); tx(o,P(1)+P(3)/2,.09,'Difference in KTC score',8,'center','middle');
y=1.545; plot(o,1.52+[0 .18],[y y],'-','Color',bl,'LineWidth',1.1); plot(o,1.61,y,'o','MarkerSize',4.2,'MarkerFaceColor',bl,'MarkerEdgeColor',bl); tx(o,1.76,y,'21 level cases',7.5,'left','middle'); plot(o,2.56+[0 .18],[y y],'-','Color',br,'LineWidth',1.1); plot(o,2.65,y,'s','MarkerSize',4.4,'MarkerFaceColor','w','MarkerEdgeColor',br,'LineWidth',.9); tx(o,2.80,y,'168 masks',7.5,'left','middle');
panel(o,.02,H-.09,'(a)'); panel(o,.02,1.545,'(b)');
fid=fopen_out('fig05_gain'); fprintf(fid,'panel,label,x_or_mean,first_or_lo95,second_or_hi95,far\n'); for i=1:numel(x), fprintf(fid,'a,phantom %d,%.6f,%.6f,%.6f,%.6f\n',i,x(i),Y(i,:)); end, S={'levels','masks'}; Lq={'Main - linearized','Gain - no perturbation','Gain - main','Gain+on-current - gain','Gain+amplitude - gain','No mask - main'}; for s=1:2, for i=1:6, fprintf(fid,'b,%s (%s),%.6f,%.6f,%.6f,\n',Lq{i},S{s},squeeze(d.contrast(s,i,:))); end, end, fclose(fid); save_all(f,W,H,'fig05_gain');
end

% ------------------------------------------------------------ helpers
function [f,o]=newfig(W,H)
v='off'; if exist('OCTAVE_VERSION','builtin'), v='on'; end
f=figure('Visible',v,'Units','inches','Position',[1 1 W H],'Color','w','InvertHardcopy','off','PaperUnits','inches','PaperSize',[W H],'PaperPositionMode','manual','PaperPosition',[0 0 W H]); try, theme(f,'light'); catch, end
o=axes('Parent',f,'Units','normalized','Position',[0 0 1 1],'XLim',[0 W],'YLim',[0 H],'Color','none','Visible','off'); hold(o,'on');   % overlay in inches: text, legends, panel letters
end
function a=ax(f,P,xl,yl)
S=get(f,'PaperSize'); a=axes('Parent',f,'Units','normalized','Position',[P(1)/S(1) P(2)/S(2) P(3)/S(1) P(4)/S(2)],'XLim',xl,'YLim',yl,'YDir','normal','Box','off','TickDir','out','LineWidth',.8,'FontName',fnt(),'FontSize',7.5,'Color','none','XColor','k','YColor','k','TickLength',[2/72/max(P(3:4)) .01]); hold(a,'on');
end
function c=uc(k)   % one Unicode character (Octave needs UTF-8 bytes)
if exist('OCTAVE_VERSION','builtin'), c=char([224+floor(k/4096) 128+mod(floor(k/64),64) 128+mod(k,64)]); else, c=char(k); end
end
function n=fnt(), global FONT; n=FONT; end
function s=nb(s), if any(s=='\'), s=regexprep(s,'(?<!\\it) ',char(160)); end, end   % MATLAB widens normal spaces in mixed roman/italic strings (PNG)
function tx(o,x,y,s,fs,h,v), s=nb(s); text(x,y,s,'Parent',o,'FontName',fnt(),'FontSize',fs,'HorizontalAlignment',h,'VerticalAlignment',v,'Color','k'); end
function ty(o,x,y,s,fs), s=nb(s); text(x,y,s,'Parent',o,'FontName',fnt(),'FontSize',fs,'Rotation',90,'HorizontalAlignment','center','VerticalAlignment','middle','Color','k'); end
function panel(o,x,y,s), text(x,y,s,'Parent',o,'FontName',fnt(),'FontSize',8,'FontWeight','bold','VerticalAlignment','middle','Color','k'); end
function ticks(a,w,v,l)   % tick labels are text objects at a fixed distance (inches) from the axis
set(a,[w 'Tick'],v,[w 'TickLabel'],{}); if isempty(l), l=arrayfun(@(q) sprintf('%d',q),v,'UniformOutput',false); end
S=get(get(a,'Parent'),'PaperSize'); P=get(a,'Position'); xl=get(a,'XLim'); yl=get(a,'YLim');
for i=1:numel(v)
    if w=='X', tx(a,v(i),yl(1)-.105*diff(yl)/(P(4)*S(2)),l{i},7.5,'center','middle'); else, tx(a,xl(1)-.05*diff(xl)/(P(3)*S(1)),v(i),l{i},7.5,'right','middle'); end
end
end
function hgrid(a,v,xl), for y=v, plot(a,xl,[y y],'-','Color',[.843 .871 .91],'LineWidth',.5); end, end
function vgrid(a,v,yl), for x=v, plot(a,[x x],yl,'-','Color',[.843 .871 .91],'LineWidth',.5); end, end
function ebar(a,x,m,lo,hi,c,w,lw), for i=1:numel(m), plot(a,[x(i) x(i)],[lo(i) hi(i)],'-','Color',c,'LineWidth',lw); if w>0, plot(a,x(i)+[-w w],[lo(i) lo(i)],'-','Color',c,'LineWidth',lw); plot(a,x(i)+[-w w],[hi(i) hi(i)],'-','Color',c,'LineWidth',lw); end, end, end
function mark(a,x,y,m,c,full,ms), if full, fc=c; else, fc='w'; end, plot(a,x(:),y(:),m,'LineStyle','none','MarkerSize',ms,'MarkerFaceColor',fc,'MarkerEdgeColor',c,'LineWidth',.85); end
function key(o,x,y,s,w,ms), dline(o,[x x+w],[y y],s{3},s{1},1.1); mark(o,x+w/2,y,s{2},s{1},s{4},ms); end
function dline(a,x,y,ls,c,lw)   % solid, dashed, dotted or dash-dot line with the dash lengths fixed in points
x=x(:)'; y=y(:)'; if strcmp(ls,'-'), plot(a,x,y,'-','Color',c,'LineWidth',lw); return; end
switch ls, case '--', D=[4 1.8]; case '---', D=[8 2]; case ':', D=[1 1.5]; case '-..', D=[5 1.6 1.1 1.6 1.1 1.6]; otherwise, D=[5 1.6 1.1 1.6]; end
f=get(a,'Parent'); S=get(f,'PaperSize'); P=get(a,'Position'); k=72*[P(3)*S(1)/diff(get(a,'XLim')) P(4)*S(2)/diff(get(a,'YLim'))];
s=[0 cumsum(hypot(diff(x)*k(1),diff(y)*k(2)))]; E=cumsum(D); u=0; X=[]; Y=[];
while u<s(end)
    for j=1:2:numel(D)
        if j==1, p=u; else, p=u+E(j-1); end
        q=min(p+D(j),s(end)); if p>=s(end), break; end
        v=[p s(s>p&s<q) q]; X=[X interp1(s,x,v) NaN]; Y=[Y interp1(s,y,v) NaN];
    end
    u=u+E(end);
end
plot(a,X,Y,'-','Color',c,'LineWidth',lw);
end
function arrow(o,p,u,s), u=u/norm(u); n=[-u(2) u(1)]; q=[p+u*s*.6;p-u*s*.6+n*s*.5;p-u*s*.6-n*s*.5]; patch('Parent',o,'XData',q(:,1),'YData',q(:,2),'FaceColor','k','EdgeColor','k','LineWidth',.3); end
function hatch(a,B,sx,sy,step)   % 45 degree lines inside the bar B = [x1 x2 y1 y2]; sx, sy: inches per data unit
w=(B(2)-B(1))*sx; h=(B(4)-B(3))*sy;
for c=-w+step/2:step:h, u=[max(0,-c) min(w,h-c)]; if u(2)>u(1), plot(a,B(1)+u/sx,B(3)+(u+c)/sy,'k-','LineWidth',.7); end, end
end
function I=rgb(V,cm), k=min(max(round((V+1)/2*(size(cm,1)-1))+1,1),size(cm,1)); I=reshape(cm(k(:),:),[size(V) 3]); end
function cm=rdbu(n), a=[5 48 97;33 102 172;67 147 195;146 197 222;209 229 240;247 247 247;253 219 199;244 165 130;214 96 77;178 24 43;103 0 31]/255; a(6,:)=1; cm=interp1(linspace(0,1,11)',a,linspace(0,1,n)'); end
function J=fillnan(J)   % nearest-neighbour rim so that the display interpolation reaches the tank wall
for k=1:3
    m=isnan(J); if ~any(m(:)), break; end
    Z=J; Z(m)=0; K=ones(3); s=conv2(Z,K,'same'); c=conv2(double(~m),K,'same'); q=m&c>0; J(q)=s(q)./c(q);
end
J(isnan(J))=0;
end
function fid=fopen_out(n), global OUT; fid=fopen(fullfile(OUT,[n '.csv']),'w'); assert(fid>0); end
function csv(n,head,M), fid=fopen_out(n); fprintf(fid,'%s\n',head); for i=1:size(M,1), fprintf(fid,'%.6g,',M(i,1:end-1)); fprintf(fid,'%.6g\n',M(i,end)); end, fclose(fid); end
function save_all(f,W,H,n)
global OUT; p=fullfile(OUT,n);
if exist('OCTAVE_VERSION','builtin')   % preview only
    for k=1:8, try, print(f,[p '.pdf'],'-dpdf'); print(f,[p '.png'],'-dpng','-r300'); break; catch, end, end
else
    f.CreateFcn='set(gcbo,''Visible'',''on'')'; savefig(f,[p '.fig']); f.CreateFcn='';   % the .fig has the final size and opens visible
    K=4;   % vector export rounds text and images to screen pixels, so draw K times larger and scale the file back
    for q={'FontSize','LineWidth','MarkerSize'}, for h=findall(f,'-property',q{1})', h.(q{1})=K*h.(q{1}); end, end
    set(f,'Units','inches','Position',[0 0 K*W K*H],'PaperSize',[K*W K*H],'PaperPosition',[0 0 K*W K*H]); drawnow
    print(f,[p '.pdf'],'-dpdf','-vector'); pdfscale([p '.pdf'],1/K,72*W,72*H);
    print(f,[p '.svg'],'-dsvg','-vector'); svgscale([p '.svg'],W,H);
    print(f,[p '.png'],'-dpng',sprintf('-r%d',600/K)); imwrite(imread([p '.png']),[p '.png'],'ResolutionUnit','meter','XResolution',600/.0254,'YResolution',600/.0254);
end
close(f); fprintf('%s  %.2f x %.2f in\n',n,W,H);
end
function pdfscale(file,k,w,h)   % scale a one-page MATLAB PDF by k to w x h points (page, contents and image patterns)
fid=fopen(file,'r'); b=fread(fid,inf,'*uint8')'; fclose(fid); s=char(b);
x=str2double(regexp(s(end-60:end),'startxref\s+(\d+)','tokens','once')); t=regexp(s(x+1:end),'(\d{10}) (\d{5}) ([nf])','tokens'); n=numel(t);
off=cellfun(@(q) str2double(q{1}),t); use=cellfun(@(q) q{3}=='n',t); e=sort([off(use) x]); out=s(1:e(1)); pos=zeros(1,n+1); hit=0;
mb=str2double(regexp(s,'/MediaBox \[0 0 [\d.]+ ([\d.]+)\]','tokens','once')); dy=k*(h/k-mb);   % MATLAB rounds the page height up
for i=find(use)
    c=s(off(i)+1:min(e(e>off(i)))); j=strfind(c,'stream'); if isempty(j), j=numel(c)+1; end, a=c(1:j(1)-1);
    if contains(a,'/PatternType 1'), m=regexp(a,'/Matrix \[([^\]]+)\]','tokens','once'); m=k*sscanf(m{1},'%f')'; m(6)=m(6)+dy; a=regexprep(a,'/Matrix \[[^\]]+\]',['/Matrix [' sprintf('%.6f ',m) ']']); end
    if contains(a,'/MediaBox'), hit=hit+1; a=regexprep(a,'/MediaBox \[[^\]]+\]',sprintf('/MediaBox [0 0 %.4f %.4f]',w,h)); a=regexprep(a,'/Contents (\d+ 0 R)',sprintf('/Contents [%d 0 R $1]',n)); end
    pos(i)=numel(out); out=[out a c(j(1):end)]; %#ok<AGROW>
end
assert(hit==1); z=sprintf('%.6f 0 0 %.6f 0 %.6f cm\n',k,k,dy); pos(n+1)=numel(out); out=[out sprintf('%d 0 obj\n<<\n/Length %d\n>>\nstream\n%sendstream\nendobj\n',n,numel(z),z)];
x=numel(out); r=regexp(s,'/Info \d+ 0 R\s+/Root \d+ 0 R','match'); out=[out sprintf('xref\n0 %d\n0000000000 65535 f \n',n+1) sprintf('%010d 00000 n \n',pos(2:end)) sprintf('trailer\n<<\n/Size %d\n%s\n>>\nstartxref\n%d\n%%%%EOF\n',n+1,r{end},x)];
fid=fopen(file,'w'); fwrite(fid,uint8(out)); fclose(fid);
end
function svgscale(file,W,H)   % same drawing, nominal size W x H inches
s=fileread(file,'Encoding','UTF-8'); h=regexp(s,'<svg[^>]*>','match','once'); assert(contains(h,'viewBox'));
q=regexprep(h,{'\swidth="[^"]*"','\sheight="[^"]*"'},{sprintf(' width="%.4fin"',W),sprintf(' height="%.4fin"',H)});
fid=fopen(file,'w','n','UTF-8'); fwrite(fid,strrep(s,h,q),'char'); fclose(fid);
end
