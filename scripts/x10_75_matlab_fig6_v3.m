function x10_75_matlab_fig6_v3
% W10 third visual trial: continuous Fig. 6 gallery (paper file Fig. 07).
% Run directly from Downloads on PC2. MATLAB R2026b, Windows, no Java.
% The source MAT files and previous figures are strictly read-only.
root = 'C:\Users\tuan\EIT\Deeplearning\EIT_EAG';
D = fullfile(root,'04_runs','EAG_W10_matlab_data');
C = fullfile(root,'04_runs','EAG_W10_fig6_continuous');
O = fullfile(root,'04_runs','EAG_W10_matlab_figs_v3');
assert(isfolder(root),'Project root not found: %s',root);
assert(~isfolder(O) && ~isfile(O),'Output already exists; refuse overwrite: %s',O);

% Pin the actual inputs supplied for this task before creating any output.
paths = {fullfile(C,'fig6_continuous.mat'); ...
    fullfile(D,'fig6_gallery.mat'); fullfile(D,'fig6_gallery_scores.csv')};
expected = [ ...
    "789798c857b7124e5e62ef3ec0d8d404db9f62cb4d5ada22dd37fbf40d5a0464"; ...
    "86e44da898678cb10c2908aa2fd94a3774fe6feb212139d95364e7f52f0a0ba0"; ...
    "f8b1b7b46a9211218c1bb0d5c4d4ab7c17e1bf203bdc1a3dbd8415e791946623"];
for i=1:numel(paths)
    assert(isfile(paths{i}),'Missing read-only input: %s',paths{i});
    assert(sha256(paths{i})==expected(i),'Input SHA-256 mismatch: %s',paths{i});
end
fprintf('W10_V3_INPUT_SHA_PASS files=%d\n',numel(paths));

% Self-install a byte-identical script copy, never overwrite.
src = [mfilename('fullpath') '.m'];
dst = fullfile(root,'03_scripts','x10_75_matlab_fig6_v3.m');
assert(isfolder(fileparts(dst)),'Missing 03_scripts directory.');
if isfile(dst)
    assert(sha256(src)==sha256(dst),'Installed script differs; refuse overwrite: %s',dst);
else
    assert(~isfolder(dst),'Script destination is a directory.');
    [ok,msg] = copyfile(src,dst); assert(ok,'%s',msg);
    assert(sha256(src)==sha256(dst),'Installed script hash mismatch.');
end
fprintf('W10_V3_SCRIPT_INSTALL_PASS\n');

% Validate actual data, cases, saved scores and class definitions.
A = load(paths{1}); G = load(paths{2});
S = readtable(paths{3},'TextType','string','VariableNamingRule','preserve');
assert(isequal(size(A.classical_delta_sigma),[6 256 256]));
assert(isequal(size(A.prob_no_augmentation),[6 3 256 256]));
assert(isequal(size(A.prob_augmented),[6 3 256 256]));
assert(isequal(size(G.images),[4 6 256 256]));
assert(isequal(size(G.lost_electrodes),[6 32]));
assert(isequal(size(G.ktc_score),[3 6]));
assert(all(ismember(G.images(:),0:2)) && all(ismember(G.lost_electrodes(:),0:1)));
assert(all(isfinite(G.ktc_score(:))) && all(G.ktc_score(:)>=0 & G.ktc_score(:)<=1));
assert(string(A.class_order)=="probability axis 2: 1 background, 2 resistive, 3 conductive");
caseID = ["L1_P1 level","L4_P1 level","L7_P1 level","L1_P3 level","L1_P1 M093","L1_P1 M097"];
assert(isequal(reshape(string(A.cases),1,[]),caseID),'Continuous case ordering differs.');
colNames = ["L1 P1","L4 P1","L7 P1","L1 P3*","D, k = 6","P, k = 6"];
assert(isequal(reshape(string(G.columns),1,[]),colNames),'Gallery column ordering differs.');
assert(height(S)==18 && isequal(reshape(string(S.run),3,6), ...
    repmat(["classical";"S-B_s42";"S-CA_s42"],1,6)));
assert(max(abs(reshape(S.ktc,3,6)-G.ktc_score),[],'all')<1e-12,'Score CSV differs from MAT.');

% Original image extent [-1,1] and native pixel-center coordinates.
% MAT row 1 is top. Keep native arrays for all checks; flip once at display
% time to use a y-up axis with the original physical orientation.
x = -1+1/256:2/256:1-1/256;
y = fliplr(x); [X,Y] = meshgrid(x,y);
disk = X.^2+Y.^2<=1;
assert(nnz(disk)==51468,'Unexpected disk geometry.');
[rr,cc] = find(squeeze(G.images(1,1,:,:))~=0);
assert(mean(rr)>128.5 && mean(cc)<128.5,'L1 P1 reference orientation mismatch.');
Z = cell(4,6); scale = zeros(1,6); agreement = zeros(2,6);
agreeN = zeros(2,6); incN = zeros(2,6); argmaxMismatch = zeros(2,6);
P = {A.prob_no_augmentation,A.prob_augmented};
for c=1:6
    gt = squeeze(G.images(1,c,:,:));
    z = double(gt==2)-double(gt==1);
    assert(~any(gt(~disk)~=0),'Ground truth inclusion outside display disk.');
    z(~disk)=0; Z{1,c}=z;
    v = double(squeeze(A.classical_delta_sigma(c,:,:)));
    assert(all(isfinite(v(disk))),'Nonfinite classical value inside tank, column %d.',c);
    scale(c)=max(abs(v(disk)));
    assert(isfinite(scale(c)) && scale(c)>0,'Invalid classical scale, column %d.',c);
    z = zeros(256,256); z(disk)=v(disk)/scale(c); Z{2,c}=z;
    for n=1:2
        % Shape 3 x 256 x 256; dimension 1 is class, row 1 remains top.
        p = double(squeeze(P{n}(c,:,:,:)));
        assert(isequal(size(p),[3 256 256]));
        assert(all(isfinite(p(:))) && all(p(:)>=0 & p(:)<=1),'Invalid probabilities.');
        assert(max(abs(sum(p,1)-1),[],'all')<1e-6,'Softmax sum mismatch.');
        d = squeeze(p(3,:,:)-p(2,:,:));
        seg = squeeze(G.images(n+2,c,:,:));
        inc = seg~=0; sg = double(seg==2)-double(seg==1);
        incN(n,c)=nnz(inc); assert(incN(n,c)>0,'Empty inclusion mask.');
        agreeN(n,c)=nnz(inc & (sign(d)==sg));
        agreement(n,c)=agreeN(n,c)/incN(n,c);
        % This extra parity check never changes the saved segmentation or scores.
        [~,arg] = max(p,[],1); argmaxMismatch(n,c)=nnz(squeeze(arg)-1~=double(seg));
        d(~disk)=0; Z{n+2,c}=d;
    end
end
for r=1:4, for c=1:6
    assert(all(isfinite(Z{r,c}(:))) && max(abs(Z{r,c}(:)))<=1+1e-12);
end, end
for c=1:6
    fprintf('FIG6_V3_CLASSICAL_SCALE column=%d case=%s max_abs=%.17g\n',c,colNames(c),scale(c));
    for n=1:2
        fprintf('FIG6_V3_SIGN_CHECK row=%d column=%d agreement=%.12g agreed=%d inclusion_pixels=%d argmax_mismatches=%d\n', ...
            n+2,c,agreement(n,c),agreeN(n,c),incN(n,c),argmaxMismatch(n,c));
    end
end
assert(all(agreement(:)>.95),'Network inclusion sign agreement <= 0.95. No figures created.');
assert(all(argmaxMismatch(:)==0),'Network argmax does not match saved segmentation.');

fonts=string(listfonts);
if any(strcmpi(fonts,'Arial')), font='Arial';
elseif any(strcmpi(fonts,'Helvetica')), font='Helvetica';
else, error('Arial and Helvetica unavailable.'); end

% All preflight checks passed. Create only the new run directory.
assert(~isfolder(O) && ~isfile(O),'Output collision: %s',O);
[ok,msg]=mkdir(O); assert(ok,'%s',msg);
logPath=fullfile(O,'checks.txt');
fid=fopen(logPath,'wt','n','UTF-8'); assert(fid>=0,'Cannot create checks.txt.');
logCleanup=onCleanup(@() fclose(fid)); %#ok<NASGU>
logline(fid,'W10_V3_INPUT_SHA_PASS files=%d',numel(paths));
for i=1:numel(paths), logline(fid,'INPUT_SHA256 %s %s',expected(i),paths{i}); end
logline(fid,'W10_V3_SCRIPT_SHA256 %s',sha256(dst));
logline(fid,'FIG6_V3_ORIENTATION_PASS centroid_row=%.6f centroid_col=%.6f',mean(rr),mean(cc));
logline(fid,'FIG6_V3_DISK_MASK pixels=%d outside=%d',nnz(disk),nnz(~disk));
for c=1:6
    logline(fid,'FIG6_V3_CLASSICAL_SCALE column=%d case=%s max_abs=%.17g',c,colNames(c),scale(c));
    for n=1:2
        logline(fid,'FIG6_V3_SIGN_CHECK row=%d column=%d agreement=%.12g agreed=%d inclusion_pixels=%d argmax_mismatches=%d', ...
            n+2,c,agreement(n,c),agreeN(n,c),incN(n,c),argmaxMismatch(n,c));
    end
end
logline(fid,'FIG6_V3_SIGN_AGREEMENT_PASS images=12 minimum=%.12g',min(agreement(:)));
logline(fid,'FIG6_V3_SCORES_UNCHANGED_PASS scores=18');

% Same 256-level blue-white-red map as W10 Fig. 7 v2; two white center entries.
t=linspace(0,1,128)'; lo=[.06 .28 .53]; hi=[.72 .10 .10];
cmap=[lo+(1-lo).*t; 1+(hi-1).*t];
assert(isequal(size(cmap),[256 3]) && all(cmap(128:129,:)==1,'all'));
W=3.5; H=2.94;
f=figure('Visible','off','Color','w','Units','inches','Position',[1 1 W H], ...
    'PaperUnits','inches','PaperPosition',[0 0 W H],'PaperSize',[W H], ...
    'PaperPositionMode','manual','InvertHardcopy','off', ...
    'DefaultAxesFontName',font,'DefaultTextFontName',font,'DefaultAxesFontSize',7.5, ...
    'DefaultTextFontSize',8,'DefaultTextInterpreter','none');
figCleanup=onCleanup(@()closeIfValid(f)); %#ok<NASGU>
colormap(f,cmap);
rowLabels={{'Ground','truth'},'Classical',{'No aug-','mentation'},{'Augmented','network'}};
x0=.43; w=.49; gap=.013; top=2.72; pitch=.59; th=linspace(0,2*pi,361);
imageCount=0; scoreCount=0; lostCount=0;
for c=1:6
    left=x0+(c-1)*(w+gap);
    figText(f,[left-.005 top+.025 w+.01 .15],colNames(c),8,font,W,H);
end
for r=1:4
    bottom=top-w-(r-1)*pitch;
    ra=axes('Parent',f,'Units','inches','Position',[.025 bottom .33 w],'Visible','off');
    text(ra,.5,.5,rowLabels{r},'Units','normalized','Rotation',90,'FontName',font, ...
        'FontSize',8,'FontWeight','normal','Interpreter','none','HorizontalAlignment','center','VerticalAlignment','middle');
    for c=1:6
        left=x0+(c-1)*(w+gap);
        ax=axes('Parent',f,'Units','inches','Position',[left bottom w w], ...
            'Color','w','FontName',font,'FontSize',7.5,'Box','off');
        % imagesc with the exact native grid, no resampling or extra smoothing.
        % Flip once only, to draw native row 1 at the top on a y-up axis.
        imagesc(ax,[x(1) x(end)],[x(1) x(end)],flipud(Z{r,c}));
        set(ax,'YDir','normal'); colormap(ax,cmap); clim(ax,[-1 1]); hold(ax,'on');
        plot(ax,cos(th),sin(th),'k-','LineWidth',.5);
        axis(ax,'equal'); xlim(ax,[-1.13 1.13]); ylim(ax,[-1.13 1.13]); axis(ax,'off');
        imageCount=imageCount+1;
        if r==1
            e=find(G.lost_electrodes(c,:)>0);
            theta=pi/2+2*pi*(e-1)/32;
            for a=theta(:)'
                plot(ax,[1 1.11]*cos(a),[1 1.11]*sin(a),'k-','LineWidth',1);
                lostCount=lostCount+1;
            end
        else
            figText(f,[left bottom-.105 w .115],sprintf('%.2f',G.ktc_score(r-1,c)),8,font,W,H);
            scoreCount=scoreCount+1;
        end
        assert(isequal(clim(ax),[-1 1]));
        if r==4 && c==6, lastAx=ax; end
    end
end
% One shared scalar colorbar. Keep the image position fixed.
oldPos=lastAx.Position;
cb=colorbar(lastAx,'southoutside'); cb.Units='inches';
cb.Position=[.94 .225 1.90 .065]; lastAx.Position=oldPos;
cb.Ticks=[-1 0 1]; cb.TickLabels={'-1','0','1'};
cb.FontName=font; cb.FontSize=7.5; cb.TickDirection='in'; cb.LineWidth=.5;
cb.Label.String='Normalized change / class probability difference';
cb.Label.FontName=font; cb.Label.FontSize=8; cb.Label.Interpreter='none';
assert(imageCount==24 && scoreCount==18 && lostCount==nnz(G.lost_electrodes));
logline(fid,'FIG6_V3_COUNT_PASS images=%d score_labels=%d lost_ticks=%d',imageCount,scoreCount,lostCount);
logline(fid,'FIG6_V3_COLOR_LIMITS [-1,1] levels=256 shared_colorbars=1');
logline(fid,'FIG6_V3_DISPLAY native_grid=256x256 outside_disk=white no_extra_smoothing=YES');
logline(fid,'FIG6_V3_NOTE Classical images are scaled separately; network images are signed class probability differences, not conductivity estimates.');

base=fullfile(O,'fig07_gallery_v3');
writeScores([base '.csv'],colNames,G.ktc_score,scale);
drawnow;
% Export physical dimensions exactly; native pixel images plus vector overlays.
exportgraphics(f,[base '.png'],'Resolution',600,'BackgroundColor','white', ...
    'Units','inches','Width',W,'Height',H,'Padding','figure');
exportgraphics(f,[base '.pdf'],'ContentType','vector','BackgroundColor','white', ...
    'Units','inches','Width',W,'Height',H,'Padding','figure');
print(f,[base '.svg'],'-dsvg','-painters');
im=imfinfo([base '.png']);
assert(abs(double(im.Width)-600*W)<=1 && abs(double(im.Height)-600*H)<=2,'PNG size mismatch.');
logline(fid,'FIG6_V3_EXPORT_PASS png=%dx%d width=%.2fin height=%.2fin',im.Width,im.Height,W,H);
logline(fid,'FIG6_V3_NOTE PDF and SVG contain native raster maps and vector text/overlays.');
% Read back the CSV before final completion. No image values in the CSV.
T=readtable([base '.csv'],'TextType','string');
assert(height(T)==6 && width(T)==5);
assert(isequal(string(T.case_label),colNames(:)));
assert(max(abs(T{:,2:4}'-G.ktc_score),[],'all')<1e-12);
assert(max(abs(T.classical_max_abs_scale(:)-scale(:)))<1e-12);
logline(fid,'FIG6_V3_CSV_PASS rows=6 scores=18 scale_factors=6');
for i=1:numel(paths)
    assert(sha256(paths{i})==expected(i),'Read-only input changed: %s',paths{i});
end
logline(fid,'W10_V3_INPUTS_UNCHANGED_PASS files=%d',numel(paths));
for ext={'.png','.pdf','.svg','.csv'}
    file=[base ext{1}]; d=dir(file); assert(isscalar(d) && d.bytes>0,'Missing output: %s',file);
    logline(fid,'OUTPUT %s bytes=%d sha256=%s',d.name,d.bytes,sha256(file));
end
logline(fid,'OUTPUT checks.txt');
logline(fid,'W10_MATLAB_FIG6_V3_COMPLETE figures=1 manuscript_modified=NO source_data_modified=NO');
clear logCleanup; clear figCleanup;
fprintf('OUTPUT_FOLDER=%s\n',O);
winopen(O);
end

function figText(f,p,s,fs,font,W,H)
p=p./[W H W H];
annotation(f,'textbox',p,'String',char(s),'FontName',font,'FontSize',fs, ...
    'FontWeight','normal','Interpreter','none','EdgeColor','none','Margin',0, ...
    'HorizontalAlignment','center','VerticalAlignment','middle','FitBoxToText','off');
end
function writeScores(path,labels,scores,scale)
fid=fopen(path,'wt','n','UTF-8'); assert(fid>=0,'Cannot create CSV.');
c=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'case_label,classical_ktc,no_augmentation_ktc,augmented_network_ktc,classical_max_abs_scale\n');
for j=1:6
    fprintf(fid,'"%s",%.17g,%.17g,%.17g,%.17g\n',labels(j),scores(1,j),scores(2,j),scores(3,j),scale(j));
end
end
function h=sha256(p)
% Windows-native SHA-256: no Java runtime required.
assert(ispc && isfile(p),'Cannot hash file: %s',p);
q=strrep(char(p),'''','''''');
cmd=sprintf('powershell.exe -NoProfile -NonInteractive -Command "$ErrorActionPreference=''Stop''; (Get-FileHash -LiteralPath ''%s'' -Algorithm SHA256).Hash"',q);
[rc,out]=system(cmd); assert(rc==0,'PowerShell SHA-256 failed for %s: %s',p,out);
out=strtrim(out); assert(~isempty(regexp(out,'^[0-9A-Fa-f]{64}$','once')),'Invalid hash for %s',p);
h=string(lower(out));
end
function logline(fid,fmt,varargin)
s=sprintf(fmt,varargin{:}); fprintf('%s\n',s); fprintf(fid,'%s\n',s);
end
function closeIfValid(f)
if isgraphics(f), close(f); end
end
