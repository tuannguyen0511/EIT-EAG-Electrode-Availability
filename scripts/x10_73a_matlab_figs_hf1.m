function x10_73a_matlab_figs_hf1
% W10 visual trial only. MATLAB R2026b. Run from 03_scripts or project root.
% No Statistics Toolbox needed. No source data or manuscript writes.
% Source schema and reference PNGs inspected; MATLAB execution not tested here.
% Fig. 7d contains TWO CSV headers in different column orders; read separately.
% Reference axis limits/offsets estimated from reference PNG ticks (not source code).
% Image panels retain native pixels; PDF/SVG use image objects plus vector overlays.
root = fileparts(fileparts(mfilename('fullpath')));
D = fullfile(root,'04_runs','EAG_W10_matlab_data');
O = fullfile(root,'04_runs','EAG_W10_matlab_figs');
assert(isfolder(D),'Missing read-only W10 data folder.');
assert(~isfolder(O) && ~isfile(O),'Output exists; refuse overwrite: %s',O);
assert(isfile(fullfile(D,'README.md')),'Missing README.md');
fprintf('%s\n',fileread(fullfile(D,'README.md')));
P = jsondecode(fileread(fullfile(D,'provenance.json')));
% MATLAB converts dots in JSON field names to underscores. Resolve using filenames.
files = dir(fullfile(D,'*')); files = files(~[files.isdir]);
sourceNames = string({files.name});
sourceSHA = strings(size(sourceNames));
for i=1:numel(sourceNames)
    sourceSHA(i)=sha256(fullfile(D,sourceNames(i)));
    fld=matlab.lang.makeValidName(char(sourceNames(i)));
    if isfield(P.files,fld)
        assert(sourceSHA(i)==string(P.files.(fld)),'Input SHA mismatch: %s',sourceNames(i));
    end
end
required = sourceNames(endsWith(sourceNames,'.mat') | (endsWith(sourceNames,'.csv') & sourceNames~="kit4_deng_distance.csv"));
assert(all(isfield(P.files,matlab.lang.makeValidName(cellstr(required)))),'Missing input provenance entry');
assert(sha256(fullfile(D,'kit4_deng_distance.csv'))=="c81689de8cba804ab2277c513ca06298e25cde769dfa356fac69e44d210623a1",'KIT4/Deng CSV SHA mismatch');
F2=rd(D,'fig2_levels.csv'); A=rd(D,'fig3a_residuals.csv'); B=rd(D,'fig3b_contrasts.csv');
F4=rd(D,'fig4_masks_by_k.csv'); F5all=rd(D,'fig5_sim_vs_measured.csv'); F5=F5all(F5all.N_valid>0,:);
G=load(fullfile(D,'fig6_gallery.mat')); GS=rd(D,'fig6_gallery_scores.csv');
T=load(fullfile(D,'fig7abc_tank.mat')); [Q,nrows7]=readDistance(D); 
assert(height(F2)==28 && height(A)==25 && height(B)==12 && height(F4)==72 && height(F5)==167 && height(GS)==18 && height(Q)==42);
assert(isequal(size(G.images),[4 6 256 256]) && isequal(size(G.ktc_score),[3 6]));
assert(isequal(size(G.lost_electrodes),[6 32]) && all(ismember(G.images(:),0:2)) && all(ismember(G.lost_electrodes(:),0:1)));
assert(isequal(size(T.values),[3 3 3144]) && isequal(size(T.px_cm),[3144 2]) && isequal(size(T.estimated_centers_cm),[3 3 2 2]));
assert(all(isfinite(T.values(:))) && all(isfinite(T.estimated_centers_cm(:))) && all(ismember(T.lost_electrodes(:),0:1)));
assert(all(isfinite(Q.mean_mm)) && all(Q.lo95<=Q.mean_mm & Q.hi95>=Q.mean_mm));
assert(all(isfinite(F2.mean)) && all(F2.seed_min<=F2.mean & F2.seed_max>=F2.mean));
assert(all(F4.lo<=F4.mean & F4.hi>=F4.mean) && all(B.lo<=B.mean & B.hi>=B.mean));
rho=[spearman(F5.sim,F5.real),spearman(F5.sim_c,F5.real_c)];
assert(isequal(round(rho,2),[.92 .37]),'Fig5 Spearman mismatch');
% Score CSV is column-major in gallery ordering, with 3 reconstructions per column.
assert(max(abs(reshape(GS.ktc,3,6)-G.ktc_score),[],'all')<1e-12,'Gallery score mismatch');
assert(isequal(reshape(string(GS.run),3,6),repmat(["classical";"S-B_s42";"S-CA_s42"],1,6)));
[rr,cc]=find(squeeze(G.images(1,1,:,:))~=0);
% Reference L1 P1 inclusion is left and below the center. MAT row 1 = top.
assert(mean(rr)>128.5 && mean(cc)<128.5,'Gallery orientation mismatch');
xy=squeeze(T.estimated_centers_cm(1,2,1,:));
assert(xy(2)<-6 && xy(2)>-8 && xy(1)<0,'Tank estimated center orientation mismatch');
fonts=string(listfonts); if any(strcmpi(fonts,'Arial')), font='Arial'; elseif any(strcmpi(fonts,'Helvetica')), font='Helvetica'; else, error('Arial and Helvetica unavailable'); end
mkdir(O); diary(fullfile(O,'checks.txt')); cleanup=onCleanup(@() diary('off')); %#ok<NASGU>
fprintf('W10_INPUT_SHA_PASS files=%d\n',numel(sourceNames));
fprintf('FIG5_SPEARMAN raw=%.15g centered=%.15g\n',rho);
fprintf('FIG6_ORIENTATION_PASS centroid_row=%.6f centroid_col=%.6f (row 1 is top; matches reference lower-left)\n',mean(rr),mean(cc));
fprintf('FIG6_SCORE_MATRIX rows=classical,S-B_s42,S-CA_s42\n'); disp(G.ktc_score);
fprintf('FIG7_ORIENTATION_PASS a2_left_estimated_center_cm=(%.12g,%.12g)\n',xy(1),xy(2));
% Restrained colors, opaque markers, and distinct marker/line combinations.
blue=[.00 .35 .64]; orange=[.72 .40 .06]; purple=[.45 .26 .60]; red=[.68 .19 .19]; green=[.00 .43 .35]; gray=[.37 .40 .44]; black=[.12 .15 .19];
clipReport=strings(6,1);

%% Fig. 2: means, network seed ranges, and individual phantom scores
f=newFig(2.18,font); ax=axesAt(f,[.17 .24 .80 .57],font);
models=["S-CA","S-T","S-B","classical"];
labels={'Augmented network','Channel exclusion','No augmentation','Classical'};
colors=[blue;purple;orange;red]; mk={'o','^','s','d'}; ls={'-','--','-.',':'};
off=[-.24,-.08,.08,.24]; h=gobjects(4,1); F2.x_plot=nan(height(F2),1); F2.seed_range_plotted=F2.model~="classical";
np=0; ne=0;
for j=1:4
    ix=find(F2.model==models(j)); [~,ord]=sort(F2.level(ix)); ix=ix(ord); R=F2(ix,:); assert(height(R)==7 && isequal(R.level(:),(1:7)'));
    x=R.level+off(j); F2.x_plot(ix)=x;
    % Same x as the means; no random jitter and no added observations.
    for p=1:3
        y=R.(sprintf('P%d',p)); q=plot(ax,x,y,'.','LineStyle','none','Color',colors(j,:),'MarkerSize',4,'HandleVisibility','off'); np=np+numel(q.XData);
    end
    if j<4
        h(j)=err(ax,x,R.mean,R.seed_min,R.seed_max,colors(j,:),mk{j},ls{j}); ne=ne+numel(h(j).XData);
    else
        h(j)=series(ax,x,R.mean,colors(j,:),mk{j},ls{j});
    end
end
xlim(ax,[.5 7.5]); ylim(ax,[0 1]); xticks(ax,1:7); yticks(ax,0:.2:1);
xlabel(ax,{'Challenge level L','(electrodes 1 to 2(L - 1) removed)'}); ylabel(ax,'KTC score');
leg(ax,h,labels,[.13 .82 .84 .15],2);
assert(np==3*height(F2) && ne==21 && sum(arrayfun(@(a)numel(a.XData),h))==height(F2));
fprintf('FIG2_COUNT_PASS source_rows=%d means=%d phantom_points=%d network_ranges=%d total_markers=%d\n',height(F2),height(F2),np,ne,height(F2)+np);
clipReport(1)=checkRange(2,ax,F2.x_plot,[F2.mean,F2.P1,F2.P2,F2.P3,F2.seed_min,F2.seed_max]);
writeExact(F2,fullfile(O,'fig2_plotted.csv')); saveFig(f,O,2);

%% Fig. 3: residuals and paired contrasts (stacked)
f=newFig(3.65,font); ax=axesAt(f,[.18 .60 .78 .31],font);
x=100*A.residual_on_current; ys=100*[A.residual_first_neighbour A.residual_second_neighbour A.residual_far];
colors=[blue;orange;gray]; mk={'o','s','^'}; h=gobjects(4,1); n=0;
for j=1:3
    h(j)=series(ax,x,ys(:,j),colors(j,:),mk{j},'none'); n=n+numel(h(j).XData);
end
h(4)=plot(ax,[-8.5 1.3],[-8.5 1.3],'--','Color',black,'LineWidth',.65);
xlim(ax,[-8.5 1.3]); ylim(ax,[-9.5 4.5]); xticks(ax,-8:2:0); yticks(ax,[-5 0]);
xlabel(ax,'On-current residual (%)'); ylabel(ax,'Residual (%)'); panel(ax,'(a)');
lg=legend(ax,h,{'First neighbor','Second neighbor','Far','Equal residuals'},'Location','northwest'); styleLegend(lg);
c1=checkRange(3,ax,x,ys); assert(n==3*height(A));
ax=axesAt(f,[.43 .13 .53 .32],font);
rows=unique(B.row,'stable'); rows=replace(rows,char(8722),'-'); B.y_plot=nan(height(B),1); h=gobjects(2,1);
plot(ax,[0 0],[.5 6.5],'-','Color',[.3 .3 .3],'LineWidth',.5,'HandleVisibility','off');
scopes=["level","mask"]; cs=[blue;orange]; ms={'o','s'}; np=0;
for j=1:2
    ix=find(B.scope==scopes(j)); [ok,ri]=ismember(replace(B.row(ix),char(8722),'-'),rows); assert(all(ok) && numel(unique(ri))==6);
    y=ri+(2*j-3)*.17; B.y_plot(ix)=y;
    h(j)=errorbar(ax,B.mean(ix),y,B.mean(ix)-B.lo(ix),B.hi(ix)-B.mean(ix),'horizontal','LineStyle','none','Color',cs(j,:),'Marker',ms{j},'MarkerFaceColor',cs(j,:),'MarkerSize',3.6,'LineWidth',.75,'CapSize',3); np=np+numel(h(j).XData);
end
set(ax,'YDir','reverse','YTick',1:6,'YTickLabel',rows,'TickLabelInterpreter','none');
xlim(ax,[-.065 .177]); ylim(ax,[.5 6.5]); xticks(ax,[-.05 0 .05 .10 .15]); xtickformat(ax,'%.2f'); xlabel(ax,'Difference in KTC score');
% Panel letter at figure left, not over the long y labels.
figText(f,[.015 .465 .08 .035],'(b)',8,'left'); leg(ax,h,{'21 level cases','168 masks'},[.41 .46 .56 .05],2);
c2=checkRange(3,ax,[B.mean B.lo B.hi],B.y_plot); assert(np==height(B));
fprintf('FIG3_COUNT_PASS residual_rows=%d residual_markers=%d contrast_rows=%d contrast_markers=%d\n',height(A),n,height(B),np);
% One CSV: long form, one row per residual marker or contrast marker.
TA=table(repmat("a",n,1),repmat(A.phantom,3,1),repelem(["first_neighbour";"second_neighbour";"far"],height(A)),repmat(x,3,1),ys(:),nan(n,1),nan(n,1),strings(n,1),strings(n,1),'VariableNames',{'panel','label','series','x','y','lo','hi','left','right'});
TB=table(repmat("b",height(B),1),B.row,B.scope,B.mean,B.y_plot,B.lo,B.hi,B.left,B.right,'VariableNames',TA.Properties.VariableNames);
writeExact([TA;TB],fullfile(O,'fig3_plotted.csv')); clipReport(2)=combineRange(c1,c2); saveFig(f,O,3);

%% Fig. 4: mask score by k, seen and unseen families
f=newFig(3.38,font); models=["S-CA","GA","S-B","classical","LC","IMP"];
labels={'Augmented network','Gain perturbation','No augmentation','Classical','Level-conditioned','Gaussian imputation'};
colors=[blue;black;orange;red;green;gray]; mk={'o','h','s','d','v','x'}; ls={'-','--','-.',':','--',':'}; off=linspace(-.42,.42,6);
F4.x_plot=nan(height(F4),1); np=0; cr=strings(2,1); fam=["seen","unseen"];
for p=1:2
    if p==1, pos=[.17 .50 .80 .31]; else, pos=[.17 .13 .80 .31]; end
    ax=axesAt(f,pos,font); h=gobjects(6,1);
    for j=1:6
        ix=find(F4.model==models(j) & F4.families==fam(p)); [~,ord]=sort(F4.k(ix)); ix=ix(ord); R=F4(ix,:); assert(height(R)==6 && isequal(R.k(:),(2:2:12)'));
        x=R.k+off(j); F4.x_plot(ix)=x; h(j)=err(ax,x,R.mean,R.lo,R.hi,colors(j,:),mk{j},ls{j}); np=np+numel(h(j).XData);
    end
    xlim(ax,[1.3 12.7]); ylim(ax,[0 .8]); xticks(ax,2:2:12); yticks(ax,0:.2:.8); ylabel(ax,'KTC score');
    if p==1
        ax.XTickLabel=[]; title(ax,'(a) Families used in training (C, R)','FontWeight','normal','FontSize',8,'HorizontalAlignment','left'); ax.Title.Units='normalized'; ax.Title.Position(1)=0;
        leg(ax,h,labels,[.14 .85 .83 .14],2);
    else
        title(ax,'(b) Families not used in training (D, P)','FontWeight','normal','FontSize',8,'HorizontalAlignment','left'); ax.Title.Units='normalized'; ax.Title.Position(1)=0; xlabel(ax,'Number k of lost electrodes');
    end
    ix=F4.families==fam(p); cr(p)=checkRange(4,ax,F4.x_plot(ix),[F4.mean(ix) F4.lo(ix) F4.hi(ix)]);
end
assert(np==height(F4)); fprintf('FIG4_COUNT_PASS csv_rows=%d markers=%d intervals=%d\n',height(F4),np,np);
writeExact(F4,fullfile(O,'fig4_plotted.csv')); clipReport(3)=combineRange(cr(1),cr(2)); saveFig(f,O,4);

%% Fig. 5: simulated/measured mask scores; k colorbar, two panels side-by-side
f=newFig(2.30,font); cmap=[.267 .005 .329;.283 .141 .458;.190 .407 .556;.125 .566 .550;.267 .749 .441;.530 .808 .275;.83 .87 .11];
% k is discrete. Marker shape also encodes k for grayscale.
markers={'o','s','^','d','v','>','p'}; kval=0:2:12; cr=strings(2,1); np=0;
for p=1:2
    if p==1, pos=[.16 .23 .34 .54]; x=F5.sim; y=F5.real; xl=[.24 .90]; yl=[.24 .70]; else, pos=[.64 .23 .34 .54]; x=F5.sim_c; y=F5.real_c; xl=[-.38 .13]; yl=[-.23 .12]; end
    ax=axesAt(f,pos,font); colormap(ax,cmap); clim(ax,[-1 13]);
    if p==1
        plot(ax,[.24 .70],[.24 .70],'--','Color',black,'LineWidth',.6,'HandleVisibility','off');
    else
        plot(ax,xl,[0 0],'-','Color',[.3 .3 .3],'LineWidth',.5,'HandleVisibility','off'); plot(ax,[0 0],yl,'-','Color',[.3 .3 .3],'LineWidth',.5,'HandleVisibility','off');
    end
    for j=1:7
        ix=F5.k==kval(j); h=series(ax,x(ix),y(ix),cmap(j,:),markers{j},'none'); h.MarkerSize=3; np=np+numel(h.XData);
    end
    xlim(ax,xl); ylim(ax,yl); if p==1, xticks(ax,[.4 .6 .8]); yticks(ax,.3:.1:.7); xlabel(ax,'Simulated score'); ylabel(ax,'Measured score'); else, xticks(ax,[-.3 -.2 -.1 0 .1]); yticks(ax,[-.2 -.1 0 .1]); xlabel(ax,{'Simulated,','centered'}); ylabel(ax,'Measured, centered'); end
    panel(ax,sprintf('(%c)',char('a'+p-1))); text(ax,.98,1.035,sprintf('\\rho = %.2f',rho(p)),'Units','normalized','FontSize',8,'Interpreter','tex','HorizontalAlignment','right','VerticalAlignment','bottom','Clipping','off');
    cr(p)=checkRange(5,ax,x,y);
end
% Explicit standalone colorbar avoids shrinking either axes.
cax=axes('Parent',f,'Units','normalized','Position',[.37 .90 .59 .045],'Visible','off'); colormap(cax,cmap); clim(cax,[-1 13]);
cb=colorbar(cax,'southoutside'); cb.Units='normalized'; cb.Position=[.37 .88 .59 .035]; cb.Ticks=kval; cb.TickLabels=string(kval); cb.FontSize=7.5; cb.FontName=font; cb.LineWidth=.5; cb.TickDirection='in';
figText(f,[.025 .866 .32 .07],'Lost electrodes k',8,'left');
assert(np==2*height(F5)); fprintf('FIG5_COUNT_PASS csv_rows=%d valid_rows=%d markers=%d rho=%.12f,%.12f\n',height(F5all),height(F5),np,rho);
writeExact(F5,fullfile(O,'fig5_plotted.csv')); clipReport(4)=combineRange(cr(1),cr(2)); saveFig(f,O,5);

%% Fig. 6: categorical segmentation gallery (4 x 6), raw pixel orientation
f=newFig(2.90,font); th=linspace(0,2*pi,361); cm=[1 1 1;blue; .94 .56 .12];
% Grid fits 3.5 in with 8 pt text; short row labels remain readable.
rowlabels={{'Ground','truth'},'Classical',{'No aug-','mentation'},{'Augmented','network'}};
colnames=string(G.columns); ww=.143; hh=.170; x0=.128; top=.925; gap=.055; imageCount=0; lostCount=0; scoreCount=0;
for c=1:6
    figText(f,[x0+(c-1)*ww .934 ww .052],char(colnames(c)),8,'center');
end
for r=1:4
    y0=top-(r-1)*(hh+gap)-hh;
    % Rotated label, centered in each row; no bold panel letters.
    ra=axes('Parent',f,'Position',[.005 y0 .095 hh],'Visible','off'); text(ra,.5,.5,rowlabels{r},'Units','normalized','Rotation',90,'FontSize',7.5,'FontName',font,'HorizontalAlignment','center','VerticalAlignment','middle','Interpreter','none');
    for c=1:6
        ax=axesAt(f,[x0+(c-1)*ww y0 ww hh],font); a=double(squeeze(G.images(r,c,:,:)));
        % MATLAB rows increase upward on these axes, so flip exactly once.
        a=flipud(a); rgb=reshape(cm(a(:)+1,:),256,256,3);
        image(ax,[-1+1/256 1-1/256],[-1+1/256 1-1/256],rgb); set(ax,'YDir','normal'); hold(ax,'on');
        plot(ax,cos(th),sin(th),'k-','LineWidth',.55); axis(ax,'equal'); xlim(ax,[-1.13 1.13]); ylim(ax,[-1.13 1.13]); axis(ax,'off'); imageCount=imageCount+1;
        if r==1
            e=find(G.lost_electrodes(c,:)>0); theta=pi/2+2*pi*(e-1)/32;
            for t=theta(:)', plot(ax,[1.00 1.11]*cos(t),[1.00 1.11]*sin(t),'k-','LineWidth',1); end
            lostCount=lostCount+numel(e);
        else
            figText(f,[x0+(c-1)*ww y0-.036 ww .038],sprintf('%.2f',G.ktc_score(r-1,c)),8,'center'); scoreCount=scoreCount+1;
        end
    end
end
assert(imageCount==24 && scoreCount==height(GS) && lostCount==nnz(G.lost_electrodes));
fprintf('FIG6_COUNT_PASS images=%d pixel_values=%d score_rows=%d score_labels=%d lost_ticks=%d\n',imageCount,numel(G.images),height(GS),scoreCount,lostCount);
% Exact pixel data, score labels and electrode records in a single CSV.
writeGallery(G,fullfile(O,'fig6_plotted.csv')); clipReport(5)="No image pixels or lost-electrode ticks are clipped; score labels are positioned below the images."; saveFig(f,O,6);

%% Fig. 7: tank maps (native 0.25 cm grid) and added localization error
f=newFig(4.55,font); ux=unique(T.px_cm(:,1)); uy=unique(T.px_cm(:,2)); assert(numel(ux)==64 && numel(uy)==64);
[okx,ix]=ismember(T.px_cm(:,1),ux); [oky,iy]=ismember(T.px_cm(:,2),uy); assert(all(okx&oky)); ind=sub2ind([64 64],iy,ix); assert(numel(unique(ind))==3144);
xe=8.65*cos(pi/2-2*pi*(0:15)/16); ye=8.65*sin(pi/2-2*pi*(0:15)/16);
rowlabels={'Two metals','Two acrylic','Acrylic + metal'}; collabels={'All electrodes','3 lost, near left','3 lost, top'};
x0=.11; ww=.294; hh=.207; rowBottom=[.72 .51 .30];
for c=1:3, figText(f,[x0+(c-1)*ww .951 ww .039],collabels{c},8,'center'); end
imageCount=0; estCount=0; elCount=0; trueCount=0;
for r=1:3
    ra=axes('Parent',f,'Position',[.004 rowBottom(r) .075 hh],'Visible','off'); text(ra,.5,.5,rowlabels{r},'Units','normalized','Rotation',90,'FontName',font,'FontSize',8,'HorizontalAlignment','center','VerticalAlignment','middle','Interpreter','none');
    figText(f,[.078 rowBottom(r)+hh-.033 .065 .033],sprintf('(%c)',char('a'+r-1)),8,'left');
    vm=T.vmax_per_row(r); assert(vm>0 && max(abs(T.values(r,:,:)),[],'all')<=vm+1e-12);
    for c=1:3
        ax=axesAt(f,[x0+(c-1)*ww rowBottom(r) ww hh],font);
        a=nan(64); a(ind)=squeeze(T.values(r,c,:)); rgb=tankRGB(a,vm);
        image(ax,[ux(1) ux(end)],[uy(1) uy(end)],rgb); set(ax,'YDir','normal'); hold(ax,'on');
        plot(ax,8*cos(th),8*sin(th),'k-','LineWidth',.55);
        lost=logical(T.lost_electrodes(c,:)); plot(ax,xe(~lost),ye(~lost),'s','LineStyle','none','MarkerSize',2.8,'Color',[.35 .35 .35],'MarkerFaceColor',[.72 .72 .72],'LineWidth',.45); plot(ax,xe(lost),ye(lost),'kx','LineStyle','none','MarkerSize',4.5,'LineWidth',.9); elCount=elCount+16;
        for o=1:2
            obj=squeeze(T.objects_xy_cm_isacrylic(r,o,:)); style='-'; if obj(3)==1, style='--'; end
            plot(ax,obj(1)+cos(th),obj(2)+sin(th),'Color','k','LineStyle',style,'LineWidth',.8); trueCount=trueCount+1;
            e=squeeze(T.estimated_centers_cm(r,c,o,:)); plot(ax,e(1),e(2),'k+','LineStyle','none','MarkerSize',4.5,'LineWidth',.9); estCount=estCount+1;
        end
        axis(ax,'equal'); xlim(ax,[-9.25 9.25]); ylim(ax,[-9.25 9.25]); axis(ax,'off'); imageCount=imageCount+1;
    end
end
ax=axesAt(f,[.17 .085 .80 .145],font); figText(f,[.015 .265 .08 .033],'(d)',8,'left');
colors=[blue;orange;green;black;green;purple;gray]; mk={'o','s','^','d','v','>','p'}; ls={'-','--','-.',':','--','-.',':'};
seriesNames=["Own one-step k=1","Own one-step k=2","Own one-step k=3","Own one-step k=4","Own network k=3","KIT4 one-step k=3","Deng one-step k=3"];
labels={'1','2','3','4','3, network','3, KIT4','3, Deng'};
off=linspace(-.24,.24,7); h=gobjects(7,1); Q.x_plot=nan(height(Q),1); np=0;
plot(ax,[-.5 5.6],[0 0],'-','Color',[.4 .4 .4],'LineWidth',.45,'HandleVisibility','off');
for j=1:7
    ix=find(Q.series==seriesNames(j)); [~,ord]=sort(Q.bin(ix)); ix=ix(ord); R=Q(ix,:); assert(height(R)==6 && isequal(R.bin(:),(0:5)'));
    x=R.bin+off(j); Q.x_plot(ix)=x; h(j)=err(ax,x,R.mean_mm,R.lo95,R.hi95,colors(j,:),mk{j},ls{j}); h(j).MarkerSize=3.3; np=np+numel(h(j).XData);
end
xlim(ax,[-.5 5.6]); ylim(ax,[-3 60]); xticks(ax,0:5); xticklabels(ax,{'0-1','1-2','2-3','3-4','4-5',[char(8805) '5']}); yticks(ax,[0 20 40]); ylabel(ax,'Added error (mm)'); xlabel(ax,'Steps to nearest lost electrode');
leg(ax,h,labels,[.17 .232 .80 .053],4); figText(f,[.17 .282 .8 .025],'Lost electrodes (adjacent)',7.5,'center');
assert(imageCount==9 && elCount==144 && estCount==18 && trueCount==18 && np==height(Q));
fprintf('FIG7_COUNT_PASS images=%d pixel_values=%d electrode_markers=%d true_circles=%d estimated_centers=%d distance_csv_rows=%d (24 one-step + 6 network + 12 KIT4/Deng) distance_markers=%d\n',imageCount,numel(T.values),elCount,trueCount,estCount,nrows7,np);
clipReport(6)=checkRange(7,ax,Q.x_plot,[Q.mean_mm Q.lo95 Q.hi95]);
assert(all(abs(T.estimated_centers_cm(:))<=9.25) && all(abs(T.px_cm(:))+.125<=9.25) && all(abs(T.objects_xy_cm_isacrylic(:,:,1:2))+1<=9.25,'all') && all(abs([xe ye])<9.25),'Tank data clips image axes');
writeTank(T,Q,xe,ye,fullfile(O,'fig7_plotted.csv')); saveFig(f,O,7);

%% Final read-only check, report file list and axis coverage
for i=1:numel(sourceNames), assert(sha256(fullfile(D,sourceNames(i)))==sourceSHA(i),'Input modified: %s',sourceNames(i)); end
fprintf('W10_INPUTS_UNCHANGED_PASS files=%d\n',numel(sourceNames));
for i=1:6, fprintf('FIG%d_AXIS_REPORT: %s\n',i+1,clipReport(i)); end
fprintf('W10_NOTE: reference limits estimated from PNGs; Fig6 and Fig7 native pixel images remain raster objects in vector containers.\n');
fprintf('W10_OUTPUT_FILES:\n'); fs=dir(O); for j=1:numel(fs), if ~fs(j).isdir, fprintf('%s (%d bytes)\n',fs(j).name,fs(j).bytes); end, end
assert(numel(dir(fullfile(O,'fig*.png')))==6 && numel(dir(fullfile(O,'fig*.pdf')))==6 && numel(dir(fullfile(O,'fig*.svg')))==6 && numel(dir(fullfile(O,'fig*_plotted.csv')))==6);
fprintf('W10_MATLAB_FIGS_COMPLETE figures=6 manuscript_modified=NO source_data_modified=NO\n');
end

%% Local helpers
function t=rd(D,name)
t=readtable(fullfile(D,name),'TextType','string','VariableNamingRule','preserve');
end
function h=sha256(p)
% Windows-native SHA-256. No Java runtime or MATLAB JVM required.
assert(ispc,'This SHA-256 helper requires Windows.');
assert(isfile(p),'Cannot read %s',p);
p=char(p);
q=strrep(p,'''','''''');
cmd=sprintf('powershell.exe -NoProfile -NonInteractive -Command "$ErrorActionPreference=''Stop''; (Get-FileHash -LiteralPath ''%s'' -Algorithm SHA256).Hash"',q);
[rc,out]=system(cmd);
assert(rc==0,'PowerShell SHA-256 failed for %s: %s',p,out);
out=strtrim(out);
assert(~isempty(regexp(out,'^[0-9A-Fa-f]{64}$','once')),'Invalid SHA-256 output for %s: %s',p,out);
h=string(lower(out));
end
function f=newFig(H,font)
f=figure('Visible','off','Color','w','Units','inches','Position',[1 1 3.5 H], 'PaperUnits','inches','PaperPosition',[0 0 3.5 H],'PaperSize',[3.5 H],'PaperPositionMode','manual','InvertHardcopy','off','DefaultAxesFontName',font,'DefaultTextFontName',font,'DefaultAxesFontSize',7.5,'DefaultTextFontSize',8,'DefaultTextInterpreter','none','DefaultAxesTickLabelInterpreter','none','DefaultLegendInterpreter','none');
end
function ax=axesAt(f,pos,font)
ax=axes('Parent',f,'Units','normalized','Position',pos,'FontName',font,'FontSize',7.5,'Box','on','TickDir','in','LineWidth',.5,'XGrid','off','YGrid','off','Color','w','Layer','top','TickLength',[.018 .018],'LabelFontSizeMultiplier',8/7.5,'TitleFontSizeMultiplier',8/7.5,'TitleFontWeight','normal'); hold(ax,'on');
end
function h=series(ax,x,y,c,m,l)
h=plot(ax,x,y,'Color',c,'Marker',m,'MarkerFaceColor',c,'MarkerEdgeColor',c,'MarkerSize',3.6,'LineStyle',l,'LineWidth',.75);
end
function h=err(ax,x,y,lo,hi,c,m,l)
h=errorbar(ax,x,y,y-lo,hi-y,'Color',c,'Marker',m,'MarkerFaceColor',c,'MarkerEdgeColor',c,'MarkerSize',3.6,'LineStyle',l,'LineWidth',.75,'CapSize',3);
end
function styleLegend(lg)
set(lg,'FontSize',7.5,'Box','off','Interpreter','none','AutoUpdate','off','ItemTokenSize',[12 8]);
end
function leg(ax,h,labels,pos,nc)
ap=ax.Position; lg=legend(ax,h,labels,'NumColumns',nc,'Location','northoutside','Orientation','vertical'); styleLegend(lg); lg.Units='normalized'; lg.Position=pos; ax.Position=ap;
end
function panel(ax,s)
text(ax,0,1.035,s,'Units','normalized','FontSize',8,'FontWeight','normal','VerticalAlignment','bottom','HorizontalAlignment','left','Clipping','off');
end
function figText(f,pos,s,fs,align)
annotation(f,'textbox',pos,'String',s,'FontName',get(f,'DefaultTextFontName'),'FontSize',fs,'FontWeight','normal','Interpreter','none','EdgeColor','none','Margin',0,'HorizontalAlignment',align,'VerticalAlignment','middle','FitBoxToText','off');
end
function r=checkRange(num,ax,x,y)
xx=xlim(ax); yy=ylim(ax); assert(all(isfinite(x(:))) && all(isfinite(y(:))),'Nonfinite plotted data in Fig %d',num);
nx=nnz(x<xx(1) | x>xx(2)); ny=nnz(y<yy(1) | y>yy(2));
if nx+ny>0
    xx=[min([xx(1);x(:)]) max([xx(2);x(:)])]; yy=[min([yy(1);y(:)]) max([yy(2);y(:)])];
    % Expand only the limits that would clip data, by a small visual margin.
    if nx>0, xlim(ax,xx+[-1 1]*.02*diff(xx)); end
    if ny>0, ylim(ax,yy+[-1 1]*.02*diff(yy)); end
    r=string(sprintf('Expanded reference range for %d x and %d y values; none omitted.',nx,ny));
else, r="No data points or interval endpoints outside the reference axis ranges."; end
end
function r=combineRange(a,b)
if a==b, r=a; else, r=a+" Second panel: "+b; end
end
function saveFig(f,O,num)
drawnow; base=fullfile(O,sprintf('fig%d',num)); p=f.Position; H=p(4);
refH=3.5*[1200 1950 1830 1230 1542 2430]/2100;
assert(abs(H/refH(num-1)-1)<=.15,'Height exceeds reference tolerance');
exportgraphics(f,[base '.png'],'Resolution',600,'BackgroundColor','white','Units','inches','Width',3.5,'Height',H,'Padding','figure');
exportgraphics(f,[base '.pdf'],'ContentType','vector','BackgroundColor','white','Units','inches','Width',3.5,'Height',H,'Padding','figure');
print(f,[base '.svg'],'-dsvg','-painters');
info=imfinfo([base '.png']); assert(abs(double(info.Width)-2100)<=1 && abs(double(info.Height)-600*H)<=2,'Export dimensions mismatch Fig%d',num);
fprintf('FIG%d_EXPORT_PASS png=%dx%d width=3.5in height=%.2fin\n',num,info.Width,info.Height,H); close(f);
end
function r=spearman(x,y)
a=rankTies(x); b=rankTies(y); a=a-mean(a); b=b-mean(b); r=(a'*b)/sqrt((a'*a)*(b'*b));
end
function r=rankTies(x)
[xs,ix]=sort(x(:)); r=zeros(size(xs)); i=1; while i<=numel(xs), j=i; while j<numel(xs)&&xs(j+1)==xs(i), j=j+1; end; r(ix(i:j))=(i+j)/2; i=j+1; end
end
function [Q,n]=readDistance(D)
% The first block is k,bin,mean_mm,lo95,hi95,n,method; the second block
% is bin,mean_mm,lo95,hi95,n,k,method. Never treat them as one rectangular CSV.
s=splitlines(string(fileread(fullfile(D,'fig7d_distance.csv')))); s=s(strlength(strtrim(s))>0); s=strip(s); hdr=find(startsWith(s,"k,bin,")|startsWith(s,"bin,mean_mm,")); assert(isequal(hdr(:),[1;26]),'Unexpected distance headers');
rows=[s(2:25);s(27:end)]; N=numel(rows); assert(N==30); k=zeros(N,1); bin=k; m=k; lo=k; hi=k; count=k; method=strings(N,1); run=repmat("Own",N,1);
for i=1:N
    z=split(rows(i),','); assert(numel(z)==7); a=str2double(z(1:6)); assert(all(isfinite(a)));
    if i<=24, k(i)=a(1);bin(i)=a(2);m(i)=a(3);lo(i)=a(4);hi(i)=a(5);count(i)=a(6); else, bin(i)=a(1);m(i)=a(2);lo(i)=a(3);hi(i)=a(4);count(i)=a(5);k(i)=a(6); end; method(i)=z(7);
end
Q=table(run,method,k,bin,m,lo,hi,count,'VariableNames',{'run','method','k','bin','mean_mm','lo95','hi95','n'});
R=rd(D,'kit4_deng_distance.csv'); assert(height(R)==12); R.method=repmat("one-step",height(R),1); R.n=nan(height(R),1); R.bin=R.bin_lower_step; Q=[Q;R(:,Q.Properties.VariableNames)]; Q.series=Q.run+" "+Q.method+" k="+string(Q.k); n=N+height(R);
end
function rgb=tankRGB(a,vm)
% Linear blue-white-red color mapping only; no spatial interpolation.
z=a/vm; z(~isfinite(z))=0; assert(all(abs(z(:))<=1+1e-12)); z=max(-1,min(1,z));
neg=[.06 .28 .53]; pos=[.72 .10 .10]; rgb=ones([size(a),3]);
for i=1:3, rgb(:,:,i)=1+max(-z,0)*(neg(i)-1)+max(z,0)*(pos(i)-1); end
end
function writeExact(T,path)
% Preserve double precision with %.17g; quote text fields including commas.
f=fopen(path,'wt','n','UTF-8'); assert(f>=0); c=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,'%s\n',strjoin(T.Properties.VariableNames,','));
for i=1:height(T)
    s=strings(1,width(T));
    for j=1:width(T)
        v=T{i,j}; if isnumeric(v)||islogical(v), s(j)=string(sprintf('%.17g',double(v))); else, v=string(v); if ismissing(v), v=""; end; s(j)=string(char(34))+replace(v,string(char(34)),string([char(34) char(34)]))+string(char(34)); end
    end
    fprintf(f,'%s\n',strjoin(s,','));
end
end
function writeGallery(G,path)
f=fopen(path,'wt','n','UTF-8'); assert(f>=0); c=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,'record,panel_row,panel_col,pixel_row_top,pixel_col_left,class_code,electrode_1based,lost,ktc\n');
[rr,cc]=ndgrid(1:256,1:256); N=numel(rr);
for r=1:4, for col=1:6
    a=double(squeeze(G.images(r,col,:,:))); fprintf(f,'pixel,%d,%d,%d,%d,%d,,,\n',[repmat(r,1,N);repmat(col,1,N);rr(:)';cc(:)';a(:)']);
    if r==1
        fprintf(f,'electrode,1,%d,,,,%d,%d,\n',[repmat(col,1,32);1:32;double(G.lost_electrodes(col,:))]);
    else
        fprintf(f,'score,%d,%d,,,,,,%.17g\n',r,col,G.ktc_score(r-1,col));
    end
end,end
end
function writeTank(T,Q,xe,ye,path)
f=fopen(path,'wt','n','UTF-8'); assert(f>=0); c=onCleanup(@()fclose(f)); %#ok<NASGU>
% Uniform schema across image pixels, true/estimated centers, electrodes and curves.
fprintf(f,'record,panel_row,panel_col,index,x_cm,y_cm,value,is_acrylic,lost,vmax,run,method,k,bin,x_plot,mean_mm,lo95,hi95,n\n');
N=size(T.px_cm,1);
for r=1:3, for col=1:3
    a=squeeze(T.values(r,col,:)); data=[repmat(r,1,N);repmat(col,1,N);1:N;T.px_cm';a(:)';repmat(T.vmax_per_row(r),1,N)];
    fprintf(f,'pixel,%d,%d,%d,%.17g,%.17g,%.17g,,,%.17g,,,,,,,,,\n',data);
    fprintf(f,'electrode,%d,%d,%d,%.17g,%.17g,,,%.17g,,,,,,,,,,\n',[repmat(r,1,16);repmat(col,1,16);0:15;xe;ye;double(T.lost_electrodes(col,:))]);
    for o=1:2
        q=squeeze(T.objects_xy_cm_isacrylic(r,o,:)); e=squeeze(T.estimated_centers_cm(r,col,o,:));
        fprintf(f,'true_center,%d,%d,%d,%.17g,%.17g,,%d,,,,,,,,,,,\n',r,col,o,q(1),q(2),q(3));
        fprintf(f,'estimated_center,%d,%d,%d,%.17g,%.17g,,,,,,,,,,,,,\n',r,col,o,e(1),e(2));
    end
end,end
for i=1:height(Q)
    fprintf(f,'distance,4,1,%d,,,,,,,"%s","%s",%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g\n',i,Q.run(i),Q.method(i),Q.k(i),Q.bin(i),Q.x_plot(i),Q.mean_mm(i),Q.lo95(i),Q.hi95(i),Q.n(i));
end
end
