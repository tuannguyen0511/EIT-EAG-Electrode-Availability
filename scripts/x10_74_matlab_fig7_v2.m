function x10_74_matlab_fig7_v2
% W10 second visual trial. Run directly from Downloads on PC2.
% Only the new script and new output directory are written. No Java needed.
root='C:\Users\tuan\EIT\Deeplearning\EIT_EAG';
D=fullfile(root,'04_runs','EAG_W10_matlab_data');
O=fullfile(root,'04_runs','EAG_W10_matlab_figs_v2');
assert(isfolder(D),'Missing source data folder: %s',D);
assert(~isfolder(O) && ~isfile(O),'Output exists; refuse overwrite: %s',O);
% Install a byte-identical copy if invoked from Downloads; never overwrite.
src=[mfilename('fullpath') '.m']; dst=fullfile(root,'03_scripts','x10_74_matlab_fig7_v2.m');
assert(isfolder(fileparts(dst)),'Missing 03_scripts directory');
if isfile(dst)
    assert(sha256(src)==sha256(dst),'Installed script differs; refuse overwrite.');
else
    assert(~isfolder(dst),'Script path is a directory');
    [ok,msg]=copyfile(src,dst); assert(ok,'%s',msg);
    assert(sha256(src)==sha256(dst),'Installed script hash differs');
end
fprintf('W10_V2_SCRIPT_INSTALL_PASS\n');
% Pin all 18 source members against the original ZIP, not only a before/after hash.
sourceNames=[
    "README.md";
    "current_fig03_sealed_levels_w9.png";
    "current_fig04_gain_mechanism_w9.png";
    "current_fig05_sim_vs_measured_masks_w9.png";
    "current_fig06_sealed_masks_by_k_w9.png";
    "current_fig07_gallery_w9.png";
    "current_fig08_second_tank_w10.png";
    "fig2_levels.csv";
    "fig3a_residuals.csv";
    "fig3b_contrasts.csv";
    "fig4_masks_by_k.csv";
    "fig5_sim_vs_measured.csv";
    "fig6_gallery.mat";
    "fig6_gallery_scores.csv";
    "fig7abc_tank.mat";
    "fig7d_distance.csv";
    "kit4_deng_distance.csv";
    "provenance.json";
];
expectedSHA=[
    "d3c1860facc33ca640909dadc366465d167624d2996ef1c73a5f4cecb023ee19";
    "7b76b1febcbac89235bbd60568aea464b8e378b754439f74ace3cc578a7bab6e";
    "c046c99ff60b11cf573900ea68f9a08c0d405607fda9cc8497824399176d83a9";
    "da16f06b6ed53ca737030bfedb8b465304c8fe1588abd36f95d7aae8f4b4c8e3";
    "b6d9da4b979cb96ad7dca456255103e5cf331a6c2883774699c8b9680ec26217";
    "f4a3d1234581dd6e4e0c20d465b64a0bf24d1c4d8617b3d2027e976386a0182f";
    "47b756fdc79cd6b65fb8dd9de90fec12cfcd65829a2bfd9cb719314e0543950f";
    "2e23cc64754f82755d577d7370b6bca2e2140abd133edd4e8a193abe58f01749";
    "1a9dcbec96fb5ee94053fae18655521527a2d9c5dadfa24fd2400211accfc71d";
    "656086c04560fdd2256d853fe294c0e0eeb38df038b62445054e7ac70af8dbe4";
    "3ef1deb3af05472b0e8bb0e391b7b7191c7f9a411f49ae7053c63faee4eb08d9";
    "4b1e0c9621266a4739e3c15c06836f592daf2dbcbf4cede1a99d7046ffe0e924";
    "86e44da898678cb10c2908aa2fd94a3774fe6feb212139d95364e7f52f0a0ba0";
    "f8b1b7b46a9211218c1bb0d5c4d4ab7c17e1bf203bdc1a3dbd8415e791946623";
    "44acf9198f3bfbb2bbd714c86da8e9205dd73c8d942487123cbf0004b96a4f7e";
    "1fdd035f88fbf28383e8301deb199a6b43fa8c85f7b93b40dfb92ab617fcbb5d";
    "c81689de8cba804ab2277c513ca06298e25cde769dfa356fac69e44d210623a1";
    "30b3fe7aa3ea77a6126c06dd3087bf3fb39e1861fc2ae8525fd4f585c8371018";
];
d=dir(D); actual=sort(string({d(~[d.isdir]).name})');
assert(isequal(actual,sourceNames),'Unexpected source file inventory');
for i=1:numel(sourceNames), assert(sha256(fullfile(D,sourceNames(i)))==expectedSHA(i),'Input SHA mismatch: %s',sourceNames(i)); end
F2=rd(D,'fig2_levels.csv'); T=load(fullfile(D,'fig7abc_tank.mat')); [Q,nrows7]=readDistance(D);
assert(height(F2)==28 && height(Q)==42 && nrows7==42);
assert(all(isfinite(F2{:,2:end}),'all') && all(F2.seed_min<=F2.mean & F2.seed_max>=F2.mean));
assert(isequal(size(T.values),[3 3 3144]) && isequal(size(T.px_cm),[3144 2]) && isequal(size(T.estimated_centers_cm),[3 3 2 2]));
assert(isequal(size(T.lost_electrodes),[3 16]) && all(ismember(T.lost_electrodes(:),0:1)) && all(sum(T.lost_electrodes,2)==[0;3;3]));
assert(all(isfinite(T.values(:))) && all(isfinite(T.px_cm(:))) && all(isfinite(T.estimated_centers_cm(:))) && all(isfinite(T.vmax_per_row)) && all(T.vmax_per_row>0));
assert(all(isfinite(Q.mean_mm)) && all(isfinite(Q.lo95)) && all(isfinite(Q.hi95)) && all(Q.lo95<=Q.mean_mm & Q.hi95>=Q.mean_mm));
xy=squeeze(T.estimated_centers_cm(1,2,1,:)); assert(xy(2)<-6 && xy(2)>-8 && xy(1)<0,'Tank orientation mismatch');
fonts=string(listfonts); if any(strcmpi(fonts,'Arial')), font='Arial'; elseif any(strcmpi(fonts,'Helvetica')), font='Helvetica'; else, error('Arial and Helvetica unavailable'); end
% Prepare interpolation before creating outputs. Linear in the convex hull;
% nearest extension only between its edge and the circular tank boundary.
step=.05; q=-8:step:8; [X,Y]=meshgrid(q,q); disk=X.^2+Y.^2<=64+1e-12;
Z=cell(3,3); maxErr=0; fringe=0; nInside=nnz(disk);
for r=1:3, for c=1:3
    v=double(squeeze(T.values(r,c,:)))/T.vmax_per_row(r);
    assert(max(abs(v))<=1+1e-12,'Normalized input outside limits');
    F=scatteredInterpolant(T.px_cm(:,1),T.px_cm(:,2),v,'linear','none');
    a=F(T.px_cm(:,1),T.px_cm(:,2)); assert(all(isfinite(a)));
    maxErr=max(maxErr,max(abs(a-v)));
    g=F(X,Y); need=disk & ~isfinite(g); fringe=fringe+nnz(need);
    F.ExtrapolationMethod='nearest'; g(need)=F(X(need),Y(need));
    g(~disk)=NaN; assert(all(isfinite(g(disk))) && max(abs(g(disk)))<=1+1e-12);
    Z{r,c}=g;
end,end
assert(maxErr<1e-6,'Interpolation parity failed: %.17g',maxErr);
mkdir(O); diary(fullfile(O,'checks.txt')); dc=onCleanup(@()diary('off')); %#ok<NASGU>
fprintf('W10_INPUT_SHA_PASS files=%d\n',numel(sourceNames));
fprintf('FIG7_V2_INTERPOLATION_PASS max_abs_diff=%.17g tolerance=1e-6 step_cm=%.2f grid=%dx%d\n',maxErr,step,numel(q),numel(q));
fprintf('FIG7_V2_BOUNDARY nearest_extension_pixels=%d total_inside_pixels=%d (display only)\n',fringe,9*nInside);
fprintf('FIG7_V2_ORIENTATION_PASS a2_left_estimated_center_cm=(%.12g,%.12g)\n',xy(1),xy(2));
blue=[.00 .35 .64]; orange=[.72 .40 .06]; purple=[.45 .26 .60]; red=[.68 .19 .19];
%% Fig. 2: means, network seed ranges, and individual phantom scores
f=newFig(2.18,font); ax=axesAt(f,[.17 .24 .80 .57],font);
models=["S-CA","S-T","S-B","classical"];
labels={'Augmented network','Channel exclusion','No augmentation','Classical'};
colors=[blue;purple;orange;red]; mk={'o','^','s','d'}; ls={'none','none','none','none'};
off=[-.24,-.08,.08,.24]; h=gobjects(4,1); F2.x_plot=nan(height(F2),1); F2.seed_range_plotted=F2.model~="classical";
np=0; ne=0;
for j=1:4
    ix=find(F2.model==models(j)); [~,ord]=sort(F2.level(ix)); ix=ix(ord); R=F2(ix,:); assert(height(R)==7 && isequal(R.level(:),(1:7)'));
    x=R.level+off(j); F2.x_plot(ix)=x;
    % Same x as the means; no random jitter and no added observations.
    for p=1:3
        y=R.(sprintf('P%d',p)); ph=plot(ax,x,y,'.','LineStyle','none','Color',colors(j,:),'MarkerSize',4,'HandleVisibility','off'); np=np+numel(ph.XData);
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
fprintf('FIG2_V2_COUNT_PASS source_rows=%d means=%d phantom_points=%d network_ranges=%d total_markers=%d\n',height(F2),height(F2),np,ne,height(F2)+np);
fprintf('FIG2_V2_AXIS_REPORT: %s\n',checkRange(2,ax,F2.x_plot,[F2.mean,F2.P1,F2.P2,F2.P3,F2.seed_min,F2.seed_max]));
assert(all(arrayfun(@(a)strcmp(a.LineStyle,'none'),h)),'Level means must be unconnected');
writeExact(F2,fullfile(O,'fig2_v2_plotted.csv')); saveV2(f,O,'fig2_v2');


%% Fig. 7: shared normalized color scale and separate distance panel
% The requested three 0.9-in rows plus a 1.5-in axes consume 4.2 in
% before labels, colorbar and gaps. Use 5.25 in to keep fonts readable.
H=5.25; f=newFig(H,font); w=.90; gap=.04; x0=.46; bottom=[4.13 3.19 2.25];
coltitles={'All electrodes','Three lost, near','Three lost, far'};
rowtitles={'Two metals','Two acrylic','Acrylic + metal'};
for c=1:3, figText(f,inchpos([x0+(c-1)*(w+gap),5.04,w,.18],H),coltitles{c},8,'center'); end
% Exact white at the two central entries of a 256-level map.
lo=[.06 .28 .53]; hi=[.72 .10 .10]; t=linspace(0,1,128)'; cmap=[lo+(1-lo).*t; 1+(hi-1).*t];
th=linspace(0,2*pi,361); theta=pi/2-2*pi*(0:15)/16; delta=5*pi/180;
imgN=0; elN=0; lostN=0; objN=0; estN=0;
for r=1:3
    la=axes('Parent',f,'Position',inchpos([.025 bottom(r) .19 w],H),'Visible','off');
    text(la,.5,.5,rowtitles{r},'Units','normalized','Rotation',90,'FontName',font,'FontSize',8,'FontWeight','normal','HorizontalAlignment','center','VerticalAlignment','middle','Interpreter','none','Clipping','off');
    figText(f,inchpos([.23 bottom(r)+w-.15 .21 .15],H),sprintf('(%c)',char('a'+r-1)),8,'left');
    for c=1:3
        ax=axesAt(f,inchpos([x0+(c-1)*(w+gap) bottom(r) w w],H),font);
        g=Z{r,c}; hIm=imagesc(ax,q,q,g); hIm.AlphaData=double(disk);
        set(ax,'YDir','normal'); colormap(ax,cmap); clim(ax,[-1 1]); hold(ax,'on');
        plot(ax,8*cos(th),8*sin(th),'k-','LineWidth',.5);
        for e=1:16
            a=linspace(theta(e)-delta,theta(e)+delta,31);
            col=[.35 .35 .35]; lw=2;
            if T.lost_electrodes(c,e), col=[0 0 0]; lw=3.5; lostN=lostN+1; end
            plot(ax,8*cos(a),8*sin(a),'Color',col,'LineWidth',lw,'Clipping','off'); elN=elN+1;
        end
        for o=1:2
            v=squeeze(T.objects_xy_cm_isacrylic(r,o,:)); ls='-'; if v(3)==1, ls='--'; end
            plot(ax,v(1)+cos(th),v(2)+sin(th),'k','LineStyle',ls,'LineWidth',.65); objN=objN+1;
            est=squeeze(T.estimated_centers_cm(r,c,o,:));
            plot(ax,est(1),est(2),'ko','MarkerFaceColor','k','MarkerEdgeColor','k','MarkerSize',3,'LineStyle','none'); estN=estN+1;
        end
        axis(ax,'equal'); xlim(ax,[-8.4 8.4]); ylim(ax,[-8.4 8.4]); axis(ax,'off');
        assert(isequal(clim(ax),[-1 1])); imgN=imgN+1;
        if r==3 && c==3, lastAx=ax; end
    end
end
% Use a genuine scalar colorbar with one common scale. Keep the last image fixed.
oldPos=lastAx.Position; cb=colorbar(lastAx,'southoutside'); cb.Units='normalized';
cb.Position=inchpos([.80 2.15 2.0 .075],H); lastAx.Position=oldPos;
cb.Ticks=[-1 0 1]; cb.FontName=font; cb.FontSize=7.5; cb.TickDirection='in'; cb.LineWidth=.5;
cb.Label.String='Normalized conductivity change'; cb.Label.FontSize=8; cb.Label.Interpreter='none';
fprintf('FIG7_V2_COLOR_LIMITS [-1,1] levels=%d shared_colorbars=1\n',size(cmap,1));
fprintf('FIG7_V2_LAYOUT width_in=3.5 height_in=5.25 image_axes_in=0.90 panel_d_axes_in=1.50\n');
assert(imgN==9 && elN==144 && lostN==18 && objN==18 && estN==18);

% Panel (d): retain earlier offsets, now centered in bins at 0.5,...,5.5.
ax=axesAt(f,inchpos([.55 .42 2.83 1.50],H),font);
figText(f,inchpos([.12 1.92 .25 .15],H),'(d)',8,'left');
seriesNames=["Own one-step k=1","Own one-step k=2","Own one-step k=3","Own one-step k=4","Own network k=3","KIT4 one-step k=3","Deng one-step k=3"];
labels={'1 lost','2 lost','3 lost','4 lost','3 lost, network','3 lost, KIT4','3 lost, Deng'};
colors=[lines(4);0 0 0;.45 .45 .45;.45 .45 .45]; mk={'o','s','^','d','^','v','o'}; ls={'-','-','-','-','-','--',':'};
off=linspace(-.24,.24,7); h=gobjects(7,1); Q.x_plot=nan(height(Q),1); np=0;
for j=1:7
    ix=find(Q.series==seriesNames(j)); [~,ord]=sort(Q.bin(ix)); ix=ix(ord); R=Q(ix,:);
    assert(height(R)==6 && isequal(R.bin(:),(0:5)'));
    x=R.bin+.5+off(j); Q.x_plot(ix)=x;
    h(j)=err(ax,x,R.mean_mm,R.lo95,R.hi95,colors(j,:),mk{j},ls{j}); h(j).MarkerSize=3.6; h(j).LineWidth=.8;
    if j>=5, h(j).MarkerFaceColor='none'; end
    if j==5, h(j).LineWidth=1.2; end
    np=np+numel(h(j).XData); fprintf('FIG7_V2_PANELD_SERIES %s points=%d\n',labels{j},numel(h(j).XData));
end
assert(np==height(Q) && all(isfinite(Q.x_plot)));
ytop=max(40,10*ceil(max(Q.hi95)/10)); ymin=min(0,.5*floor(min(Q.lo95)/.5));
xlim(ax,[0 6]); ylim(ax,[ymin ytop]); xticks(ax,.5:1:5.5); xticklabels(ax,{'0-1','1-2','2-3','3-4','4-5','>=5'}); yticks(ax,0:10:ytop);
ylabel(ax,'Added localization error (mm)'); xlabel(ax,{'Distance to nearest lost electrode','(electrode steps)'});
lg=legend(ax,h,labels,'Location','northeast','NumColumns',2); styleLegend(lg); lg.ItemTokenSize=[9 8];
assert(all(Q.lo95>=ymin & Q.hi95<=ytop));
fprintf('FIG7_V2_AXIS_REPORT: %d means and %d lower CI endpoints below 0; y limits [%.2f, %.2f] mm, all retained; maximum upper CI %.12g mm.\n',nnz(Q.mean_mm<0),nnz(Q.lo95<0),ymin,ytop,max(Q.hi95));
fprintf('FIG7_V2_COUNT_PASS images=%d source_pixels=%d electrode_arcs=%d true_circles=%d estimated_centers=%d distance_markers=%d\n',imgN,numel(T.values),elN,objN,estN,np);
writeTankV2(T,Q,Z,X,Y,disk,theta,delta,fullfile(O,'fig7_v2_plotted.csv'));
saveV2(f,O,'fig7_v2');

% Final integrity and file checks.
for i=1:numel(sourceNames), assert(sha256(fullfile(D,sourceNames(i)))==expectedSHA(i),'Input modified: %s',sourceNames(i)); end
fprintf('W10_INPUTS_UNCHANGED_PASS files=%d\n',numel(sourceNames));
for ext=["png","pdf","svg","csv"], assert(numel(dir(fullfile(O,"*."+ext)))==2,'Output count mismatch: %s',ext); end
fprintf('W10_OUTPUT_FILES:\n'); fs=dir(O); for j=1:numel(fs), if ~fs(j).isdir, fprintf('%s (%d bytes)\n',fs(j).name,fs(j).bytes); end,end
fprintf('W10_MATLAB_FIGS_V2_COMPLETE figures=2 manuscript_modified=NO source_data_modified=NO\n');
winopen(O);
end

function p=inchpos(p,H)
p=p./[3.5 H 3.5 H];
end
function saveV2(f,O,name)
drawnow; p=f.Position; H=p(4); b=fullfile(O,name);
exportgraphics(f,[b '.png'],'Resolution',600,'BackgroundColor','white','Units','inches','Width',3.5,'Height',H,'Padding','figure');
exportgraphics(f,[b '.pdf'],'ContentType','vector','BackgroundColor','white','Units','inches','Width',3.5,'Height',H,'Padding','figure');
print(f,[b '.svg'],'-dsvg','-painters');
info=imfinfo([b '.png']); assert(abs(double(info.Width)-2100)<=1 && abs(double(info.Height)-600*H)<=2,'Export dimensions mismatch');
fprintf('%s_EXPORT_PASS png=%dx%d width=3.5in height=%.2fin\n',upper(name),info.Width,info.Height,H); close(f);
end

function writeTankV2(T,Q,Z,X,Y,disk,theta,delta,path)
% CSV: original and displayed pixel samples, circle and arc parameters,
% distance data with display offsets. All numerical data use 17 digits.
f=fopen(path,'wt','n','UTF-8'); assert(f>=0); cleanup=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,'record,panel_row,panel_col,index,x_cm,y_cm,raw_value,normalized_value,vmax,radius_cm,theta_rad,half_width_rad,is_acrylic,lost,run,method,k,bin,x_plot,mean_mm,lo95,hi95,n\n');
N=size(T.px_cm,1); M=nnz(disk); xx=X(disk); yy=Y(disk);
for r=1:3, for c=1:3
    a=squeeze(T.values(r,c,:)); vm=T.vmax_per_row(r); v=a/vm;
    fprintf(f,'source_pixel,%d,%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,,,,,,,,,,,,,,\n',[repmat(r,1,N);repmat(c,1,N);1:N;T.px_cm';a(:)';v(:)';repmat(vm,1,N)]);
    g=Z{r,c}; g=g(disk);
    fprintf(f,'display_pixel,%d,%d,%d,%.17g,%.17g,,%.17g,%.17g,,,,,,,,,,,,,,\n',[repmat(r,1,M);repmat(c,1,M);1:M;xx';yy';g';repmat(vm,1,M)]);
    fprintf(f,'electrode_arc,%d,%d,%d,%.17g,%.17g,,,,8,%.17g,%.17g,,%d,,,,,,,,,\n',[repmat(r,1,16);repmat(c,1,16);0:15;8*cos(theta);8*sin(theta);theta;repmat(delta,1,16);double(T.lost_electrodes(c,:))]);
    for o=1:2
        a=squeeze(T.objects_xy_cm_isacrylic(r,o,:)); e=squeeze(T.estimated_centers_cm(r,c,o,:));
        fprintf(f,'true_circle,%d,%d,%d,%.17g,%.17g,,,,1,,,%.17g,,,,,,,,,,\n',r,c,o,a(1),a(2),a(3));
        fprintf(f,'estimated_center,%d,%d,%d,%.17g,%.17g,,,,,,,,,,,,,,,,,\n',r,c,o,e(1),e(2));
    end
end,end
for i=1:height(Q)
    fprintf(f,'distance,4,1,%d,,,,,,,,,,,"%s","%s",%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g\n',i,Q.run(i),Q.method(i),Q.k(i),Q.bin(i),Q.x_plot(i),Q.mean_mm(i),Q.lo95(i),Q.hi95(i),Q.n(i));
end
fprintf('FIG7_V2_CSV_PASS original_pixels=%d interpolated_pixels=%d distance_rows=%d\n',numel(T.values),9*M,height(Q));
end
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
