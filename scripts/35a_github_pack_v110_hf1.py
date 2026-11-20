#!/usr/bin/env python3
"""EIT_EAG GitHub v1.1.0 IN-PLACE release packager (Python stdlib only).

Read-only source: D:/Tuan/EIT/Deeplearning/EIT_EAG
Existing Git worktree: D:/Tuan/EIT/Deeplearning/EIT_EAG_release

The script NEVER commits, pushes, tags, or creates a GitHub release.
--dry-run reads, hashes, and plans; it does not write to either root.
"""
from __future__ import annotations

import argparse
import base64
import datetime
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass

ROOT = Path('D:/Tuan/EIT/Deeplearning/EIT_EAG')
DEST = Path('D:/Tuan/EIT/Deeplearning/EIT_EAG_release')
REPO = 'tuannguyen0511/EIT-EAG-Electrode-Availability'
SIZE_LIMIT = 50_000_000
GITHUB_ASSET_LIMIT = 2 * 1024 ** 3
VERSION = '1.1.0'
EXCLUDED_FOLDER_NAMES = {'checkpoints', 'backup', 'stage', 'classical_partials',
                         'ktc_vendor', 'ktc_vendor_matlab', '__pycache__'}
EXCLUDED_TOKENS = ('backup', '.bak', '_r0_', 'before_', '__pycache__')
RESULT_EXTS = {'.csv', '.json', '.parquet', '.png', '.md', '.sha256'}
TEXT_EXTS = {'.py', '.m', '.md', '.csv', '.json', '.txt', '.sha256', '.cff',
             '.yaml', '.yml', '.toml', '.ini', '.cfg', '.tex', '.rst', '.sh'}
BAD_PATTERNS = {
    '@gmail.com': re.compile(re.escape(b'@gmail.com'), re.I),
    '@mail.nchu.edu.tw': re.compile(re.escape(b'@mail.nchu.edu.tw'), re.I),
    'computer://': re.compile(re.escape(b'computer://'), re.I),
    'D:\\': re.compile(re.escape(b'D:\\'), re.I),
    'D:/': re.compile(re.escape(b'D:/'), re.I),
    '/sessions/': re.compile(re.escape(b'/sessions/'), re.I),
}
REV1 = ('EAG_REV_A_oed', 'EAG_REV_A_stats', 'EAG_REV_B_LC_s42',
        'EAG_REV_B_PA_s42', 'EAG_REV_C2_parity', 'EAG_REV_C_classical',
        'EAG_REV_D2_detector', 'EAG_REV_D_eval')
REV2 = ('EAG_REV2_A_gain', 'EAG_REV2_B_gainnorm', 'EAG_REV2_B_HF1_audit',
        'EAG_REV2_C_GA_s42', 'EAG_REV2_C_GACA_s42', 'EAG_REV2_C_eval',
        'EAG_REV2_D_stats', 'EAG_REV2_D_HF4_audit')
NEW_WEIGHTS = ('EAG_REV_B_LC_s42', 'EAG_REV_B_PA_s42',
               'EAG_REV2_C_GA_s42', 'EAG_REV2_C_GACA_s42')

# EXACT reference snapshots supplied by the project Director. Generated into this
# script at release preparation time, not read from a mutable external URL.
README_V100_B85 = 'BOq63WpZU8MQmkbbaHQGWpf}#VQFk2O<{C&WpZ;mAVq9tV{~$FWMwTuc4293VPa`)X>@rYM`dnha$#&~dSP^FZ*CxIZXir$VRCL|WFSRJR0;|~AaiMMXKZCHZe?_LZ*prOVRB<=X>?^{bairNAaHVTV`X!5Wpf~5a$;$8a$$0LAZ2W2V{~$FWMv?8bz*a6baNnSZXjiBWn*-5X=7n*AZcxIWn^J)V`U(8Z*6a9a$#_2c_1i7NmMB=AXI2&AaiteWO*QEcwud6Ze?>IWo%_*baHQGWi4!PV_|e@Z*CxEW@cq$baNneb7^j8Aa8JVX>DO_AZ2)PWpZh4Wo~p~Y#?N1b7^O8ASh2oL@6L-WpiV4X>fFJa&sVIZe$>1Z*Fv9V{|QKa%pCCAYpZ9ZDnqBVRUJ4ZZ056bRcPNV{CO~Wpf~5AaHVJa%E>}b97~LWn?TMZ*FBRb7*gLAaiA5Y-MC1Wp-g~bzyXAZ*CxOZXk4MWgs#!AWKw3GB7eTAZ2!8Y;|FDX>V>IaA;v}bZ>2QEFfWQZ*FIEX=G&}b7^gLY+-b1Z*CxAZe$>3cyMfQa$$6Da(N&zHZ5grWn*-5Z)9a4VQyh;d2?lRE+ABBWgv59VQgh&AY@^5VIW~{WFT^3cOYb8bYXL4baNnKa%CWHZ*(AJX>)XPX<~JBWn>^}ZXk4MX>%ZQWpHnEX>@OLc`gbHBO@S0VRT_2b8mHWV`Xy+3N0W@R6{Z_GBY|LXmoUNb2=|CdSz~JWN$8Sa%V4cWn*u0WOFYuFf=hZI509UAVhC>ZftL1WFT~CWgu^6W@%$-VQe5!d30!RZXjuGaBO95Wo~p~bZKvHAaiAKVRB(~Wo&sMVQyp~aBN{?WguyEb0BSRWOZz1b0BqYWMy(7U~^+~X>fFNFKcvTUv_0~WN&gWU?5?0AaZ4Kb!l>CWFTUBAarPDAaHVTYGq?|Aai4KX>fFNE+ABBWgv8DX>w#OaA9(Ec_2$vLm+c+b#h~6AZc?TWMyn=Vr6n+bY*OLAZ2)CY;|O1WFTg8Z*3rSXlZjGa%FIDb7^#Ma(ONaEg(;DWo{rcL?A^;R3KzwbYXL4bUGktbaZfYIxjC~X>fBcW@#^PaAj^SWMOn+b7gdMFJ)<TEo5PIVRL14b1yPvEoE$FV{~$9V_|G9X>D+2WMOV&Wi51XZEt6CVQ^@9Eo5PIVRL14FCZvka#(40Ix#meG%hePF*i6VJ0N3Wb7gZNG2(!eGBO}{WpZU8b#rB8E($FmK_GKwaA9&`bY&nnIW1#hb7dfOVQy<6WMOn+b7gcOcVTlNZ(?*|X>Mg?AZBuJZ6HKtZf786bRc1DE-WA_Nkv6PAXIW;ZgXK{bZKvHb0BYSAW3dyb#rubX<=+2MQmkbbaHQQX=8ILASg00GBznJAVg0|Iv{9tbZ~PzFE3<oX)bSaXD=}@E-^7MIWJU6MJ_ThGBz$VHa9gfFg80Na%FLKWpi{OVPj)ub8{eOa&K)QbZBKDZ*pm8X>MU`AYpZMXm4_JE(!`GBOp>`aBp*IbZ>HbAY*TCbY*UIa|#MAAYgN2a%pgMb1z^zAaiAGWn*+@WFT~Ja4l?Qc4cfJP<eD{Z*CxAZe$=$K~zjZLLg>oY-MvSAZ2)CY;|O5Zf783VPk7`a3EuEaA{?8AYpD~AarPHa%3%VVRCeNAZ>4Cb!=sGE($FmU~qC}a%E>PU^*aha%FO5XK8bEa$$67Z*CxDZ)0_BWo~qHAYpD~AYpA~Ze(p`Zgg`l3N0XDa%E$0a%6KaU^*aXa&LNNZXj}XZXj}HXK8bEa(OHua&>HFb1Wc4X>w&_bZ>GXa%E$0a%6KXAYpD~AarPDAZKN6WpZJ3Wn>_7Wo%_(b7d`PVRL98VQ_F|Ze(eAE($FmU~OS@YjZDPIv{Ofb88@CVRUq5a%p9AEFfcHZf|aBV_|F{ZDDY5X>MmMAYpD~AWua^AY^58V{&P5bZ>HVE($FmU}IryX<~9=bZKvHFJL+#W^!+OWo{sLZ)|j7XJsvJZ*py6Y-xI7bZKvHAaG%FVQpn}WpZ;MVQyp~b7^gLY+-b1Z*CxMZ*666baO5WEg)cWWpj0GbaO9rWnpY(WG`SkAZBuJdSz}Pb7OCEX>MmAVQyp~b7f&{X>MmAa%E$0a%6KXAZ~ATAaY@MAaiA5Y-MC1ZDnC|b#i5GWo~qHE($FmU~*-1b!>EVFLP;aFJL+#b7^gLY+-b1Z*CxGVRU74AYpD~AV@MGb9HTPVRC6@b1n)kAYgK3b9HQVb1yMAWo$2CIv_DNEoE$FV{~$FWMv>_cyMfQa$$6Da(N(QZ*6d4a%ppKZXk4FVr*q|E($FmU~pk@WpXc9FfU*%AYgD|aAk5YS1@8PU^*ahbz*F3V_|e@Z*CxTVPb4$b0A@EWFTf~XLWLAb1n)kAYgK3Y-M3{WnW=)b7gdMFJL+#Wq4z3b!25^AZBuJZ6HT!bRcMHb98TVc{?C-Wo%_(b7dfQF)lDJFd$=ZZggR3ZgU`GXk}w-aBpdDbaNnKZe$>1Z*Fv9V{{;FX<~9=a%p9AE(!`GBOp*|aAj<1Ze<{Ea%5$43JQE6Q*>cxWgvVYOmAahY#?)Ea%pgMD03+wX>Ma|b!25^AZczObZBXFAaG%0Yhh<)AbbjZEiEm4EiEm43Va|<VRLJ9AbcQOU@|acUwAQJZDDh3b6;;|WG--dU|lG4V{&P5baO8<Fk@eMF<)(Ab8B;7Z)IdIaCs>#AX{KDGhbmbUvP47bZ=vCY+r3<V`yP+X>)BZaCu-|D05?SX>fFNFEKM;VKHBDa&L5RV{dF<ZDnI<VQy)2Z7y(mDIk0bd>~V4ZFOv6bZKvHAbcQBZ*(AOZewh9WMyO^VQp`2XCQNBY-M9~Wn>_9Z*VPaWp-t3Aai4KX>fFNJ0NLpb8uy2bRb}JV{&P5baO9YE+Bjgd>~InL?AC9ZDnI<VQy)2ZF3-eAX{KCG+%FJWM5=ub7OL8aCC2Sb1rasU|lG4V{&P5baO8-G+%FJWM5=ub7OL8aCC2Sb1rasDJ&pcU@<daVKHBDa&L5RV{dF<ZDnI<VQy)2Z7y(mU|lG4V{&P5baO8;GhbmbUvP47bZ=vCY+r3<V`yP+X>)BZaCs>#AX{KEFk@eMF<)(Ab8B;7Z)IdIaCu-|D05?SX>fFNFETJ=UwAQJZDDh3b6;;|WG--dDIk0bd>~YEVQFq@Zf78TAX{KDHeYjJbaG*7ZZ2?nU|lG4V{&P5baO8;HeYjJbaG*7ZZ2?nDJ&pcU@|dZcrssfa$#w1E^v8ZT_|&7a%pgMb1yP6UwATKbaG*7ZZ2?nDIk0bd>~V4ZFOv6bZKvHAZ2!8Y;|FDX>V>Id>~t3F*agfb6;h4VQh6_bY(7Zd0<^Ab7OL8aCCDoF*agfb6;h4VQh6_bY(7Zc_}O)TVOIVV_$eOUuAY-Y;|FDWnXhNGA?j=U|lG4V{&P5baO8<F=JnNGGAqOVQh6_bY)+2G%_x5c_|=#3Va|)G9Y{)TVOFZVqbG#Wp-g~bzyX6E^v8ZT_|&7a%pgMb1yMAVqbG#Wp-g~bzyX6E^v7%EFfE8F*9FbF<)?UZ**^CZ){&}Wn*YzZfSFEE^v8ZT_|&7a%pgMb1yM7Utuv{aB^>SZ)0z4Uu|V$Xkl(?b8Rkgc_|=#3Va|_WnpY(WFT~9b95klAX{KDH(zHoa9?v}VQgh&Uvy=2bS`jtU|lG4V{&P5baO8;H(zHoa9?v}VQgh&Uvy=2bS`jtDIk0bd>}D4EoE$FV{~$FWMv?8baiBTAbcQOU@|acUwAQJZDDh3b6;;|WG--dU|lG4V{&P5baO8<Fk@eMF<)(Ab8B;7Z)IdIaCs>#AX{KEF<*ExUvzR|X>KlXd0<^Ab7OL8aCCDoGBICxGGBCZVQFqIaCs>#AX{KEF=JnNGGAqOVQh6_bY)+2G%_x5d0<^Ab7OL8aCCDoGBIOccrssQc42IFVRU6*b2Kt8aCs>#AX{KEG+%f!ax!0Kc42IFVRU6KaCu-|D05?SX>fFNFETV=crtP_UuAY-Y;|FDWiD`eDIk0bd>~X|Vr*q|AYpD~AZBT2b#i5MAbcQOU@<sfcQ9XLZ*FsMY-wa+bY(7Zd0<^Ab7OL8aCCDoF*sj$FkfSDZgX#JX=Gt^WiD`eDJ&pcU@<siUw1HKUuJ1|WpgfYd0<^Ab7OL8aCCDoF*sshcQ9gKW@&h3b1rasDIk0b3RGxiAai4KX>fFNAaZ4NVQFq4bZBL1av*PVX=iC}VQe65Z)0I>AaHVTYGq?|EplaSVRUJBWgua5b9HTSbZKvHb1ooKWpHwDWOZY7X>V>IZDDyJa%FLKX>w&CZ(?*|X>Mt5XCQQFWgumEbY*gGVQe5|VRT`0Wpr~aAarPHa%3%VVRCeNAWKw3AZcxIY-Md_ZggREX>V>UAYpD~AY^55Wo~3;ZewX>b1ooMXlZjGaA9L>VP|C^WN&42AZ~ATAY*J{X>A~7cx7XCbYWs_Wgum4WG!@WEoE+GAaZ4Ja&KgHV{~b6ZXkDQbZBpNbRcwSZ*yfJX>M?JbaO5W3L_&RP;zB*WoKz~baG*IX>V>IVQyp~V`yb#YjbsNa|#MnXk{R9a&Ky7V{{;Lb#5SXWoKz~baHthX>%ZOa%FR6a&~28AYpSLU~*++Z*pXFFH%)bUs6R!NmEo(SuSm4U@jm*AaZ4FWnpt=EpKjYc_3kMaAj^}X?P%EbRcPTb0B4IWFT^7V{dX~b0BnRWgt^XK`k;hHXvwWb7&xMW*{mmWnp7zDk>mwa%FO5XK8bEa$$67Z*CxFX>4UIAa`kWXm53NAZ>4CX=Zt8Zf78LXk{R8a%pF2ZeeU7aB^>IWn*+8a%E>}b98cfE+ABBWgumEVPkY4a%F5~VRL0<EoNzKWguu_b7*CAEFfuaV{CO~X>MmAVRLh3bRc4RbY*iaAYpKDWnpq4X>K53Q%FHFH8xXKO;av(cywSOD0FCLAY*7{V{3DDZ6Ic8Y-J#6baQ2FW*}*EAZ2)CY;|O1WGOBnRA^-&XJu|>a$$63WFTX2aCsnaW*}g4Wn*u0WOFZ4RZd@0MMp_fR8m<kZDe2|WNBt*WpZ;MW^!+BAarPDAaHVTYGq?|AZBT7WgudCAarPHb0A@GaAj^}X?QLQ3L_&Rb}=q6E-)Z+Wo%_(b7df5b8}^Ma|#MqWoc(<baNnKZe$=vMNJ@MZ*Fv9V{|QYWpi+EZgXWIY-wV0VRC6@b0A@IWgua6bYWv?Wn>_9Zy<DNWgtgsbVzk#AaZ4FWnpt=EFf-gbRc7IZEb0EbY)~9VRIlyX>=fFX>4V4E+AHAa%pCHAY^ZMZftL1WOE>4XJKh>b95kdXk~L{AX7*|EiyGWAY^H0Wpi|MItmJWAVG6;Wpp5LVRUF9d>}%3bY*iOd>~UuK`k;hHXwWod@U_4d@U_4I(#iHEqn@mAYgK3Y-M3{WnW=)b7gdMFGWE|Urk?4F<*0KWn?rmUt(o*bS`joU?6-TGBq_UF*Z0XIW{#Qd>~+9I5RjlG&yB6IXPrvWiVznIW{;sIbkz0VPR!CIX7fDG&V3|H!?M0Wny79Ha22oGC49aH8nLhWMySFGch?}AbbjZAYgK3Y-M3{WnW=)b7gdMFGWE|UsEtOUqUcnb7f^@G%{aeWpi{caCBfGd>}G4H7qeUH!L<XF(7;(U}ZOEGc+?ZGdMD2Vr647G-6>eVKZcAW@0%xI5s#oVKg~3VKiYjF=H?@H8V10H8(Y5Gc{&rH)b|DIAdgGF<>Bk3Va}7a%F5~VRL0)VRLh3baO97K}TOxUsEkYUvo4vUt(o*bS`joU?6-TGBq_UF*P?VIW;#Rd>~+AGdVIjG&eCfH#synG&y20H#uQ6Ib>!wHZ(C}VrF7CGBi0fGC5>1IWc82W;tasW@R%oFf?IiHaTH4V=^^hAbbjZAYgK3Y-M3{WnW=)b7gdMFGWE|UsGRGEka*&G&5gfWpi{caCBfGd>}G4H7qeTI4m+ZHz0f<U}9l6Wnp44GdD6ZWnwilG%+(YFk@z6Ffe2?G+|?9F=IG5Ha0aiGd5;2HZeD4VKZVjH8M71G-5S0Ff=(~GGHKl3Va}7a%F5~VRL0)VRLh3baO97K}TOxUsEkYUvo4xUt(o*bS`joU?6-TGBq_UF*P?VH8(RLd>~+9FgRv3H!x)~HaTKBGBh$YGc`G5HaBK4Vq!L8Vl`niVrFDDG+{F^HZ(Y8VK*~3GB`FdGd3`0WM(j8GiGF9AbbjZAYgK3Y-M3{WnW=)b7gdMFGWE|UsGRGEki+Hb2KtvVr6r5E^u^UAbcP)H8m_TH8?CVI5i-AAYfr(G&MM3V>UHpWiVqgW;8K4VPj=uVK-)GFlJ_CHf3RDGC4P7I5T5pVPZ9AI5lNrFflM>F<~@0F*IQ_VPs$+d<uLZU~*+_Wnpt=Utx1|Wpr~dML|bjQ(sdpLqT72G&5gfWpi{caCBfGd>}G4H7qeTI4m?UH6VN-U@&DkH)A+BVL3B2FgZCfW-??rG-6~qH8*58H#B23G&VCgV`gPFG%_(WF=jVqF=06{WHB)?FkxX~HDNGeIba}s3Va}7a%F5~VRL0)VRLh3baO97K}TOxUsEkZL0@w;G+$z6b963nbYLKSATl*IEHO1WEHE-LAbcQTW@ceFIbt?3W@I>FGBjg2I5jacHDfSiG&VLdGBh}2Ffut}Wiw)9W;ixAGcqtTWinzgGh<>fH#lWCIbkp|U?6-7d>~+QWo%_(b7fy)b8}^Mb1y|fM_*H4Q!P|qb2KtvVr6r5E^u^UAbcP)H8m_TH8(6dH8&u9AYfx;WMXDBVP#@8VmUQ6F=RJ2Gcq<eFkv@kVmLHmFkxb2HD)(9I5RY4IXGr9G+|{jI59IeHfCfrWin-DVr5_;d<uLZU~*+_Wnpt=Utx1|Wpr~dML|bjQ(sdpR9|y6Ghbq5b963nbYLKSATl*IEHO1WEHXDYAbcQTV=-i9I51*1GdDCcHD)w0GBRUjGB7wfIAb?9GcY$WV`efjGdVFcH8M11IX5<8WiVl4W@IuqI5RV2V`MR9U?6-7d>~+QWo%_(b7fy)b8}^Mb1y|fM_*H4Q!P|qb2KzxVr6r5E^u^UAbcP)H8m_TH8(6dH8&u9AYd~!He@zqGcqzUWj8W3G%_$^HDhKrVL3B0GB#yqVP;`7F*i3dW-vH8F*0Q|IX5^pHDWkoHD)tqFf(OgGBsczd<uLZU~*+_Wnpt=Utx1|Wpr~dML|bjSTbKiF*aXwG%{aeWpi{caCBfGd>}M5EHE%JEIBeYAbcQTWHd8kH)CaDG-5U|GG=5sF*0UiV`gJ9GG=CFGB;#7H8wM1FkxXfIAddCIbktmW@TYzV>vc3I5jacWMXDvU?6-7d>~+QWo%_(b7fy)b8}^Mb1y|fM_*VnUqeALHeYizGGAh4b963nbYLKSAT%^AFfcMKFf}tEd>~*pIWaXdVKzB7F*#*2VP<A9GcjdhI5IXfF)(5<G-G09G&E&lGC4J7GGa6|Gcsc^Gcsl|V>vQoI5Rn9HexVfAbbjZAYgK3Y-M3{WnW=)b7gdMFJo_RbYWw3Uu<b&a$$0LUokc=ZDDj^AbcP)EHgJYEHX7SAbcQTVq#@8H8N%}W??lkG+{PlV>V?sGGj1iIAdfsH)dotIb|_6Gc__dF=AphWHDu9W@0%rWHT^hHa0P4Vl-nhU?6-7d>~+QWo%_(b7fy)b8}^Mb1!UZVsc?}d0%j7d2=pqaC%@Md>}S6EHg4SEHE}SAbcQTH)1d|FgP(eV`MTmGcaajV>e@BFk@jiGcaRfIb&oqW;ru5GBIT`I5cEqG-fk4WjHxuWH~lCH#A{3F=jY7U?6-73PE*rZ*5_8X=7n*Y<VDUZ+2y5AZBT7Wpf~5VsCb3AT=-`O+p|jWMyM%ZDDLFIv_AE3JN15AX9H<ba!ELWgvECa&u{KZgUC>Qe|Ura%5#>AW(U9Xm4&HX>N37a&U5GbY*fnAYg89bRcqNaBp&SWn^G3AXI2&AW(U9Xm4&HaA9L>VP|C^a%FLKX>w(4Wo~qHAYpQ4AZczOU~*+~b!l>CZDnqBb1rmvbYMFmb#8KHaBp&SWn>_BWpZ<AZ*FrSa%F8{X>K5OZg6RCZe?UH3JN15AVX<%VRUJ4ZVC!Pa&&29Y-J#0X>?(9X>V>iASx<wY+++%Xm4y}WpXSab#P>1bY&oSXk~67bZBKDZDDS8b7OL8aC9JPb0BbaVr*%1Xk}z7DlQ6BZ)S9NVRB_UAWmm>d1Y=OL}_JkAZ2tQVQeleASzdAWpZU8MQmkbbaHQGWpf}#VQFk2O<{C&WpZ;mAVq9tV{~$FWMwTuc4293VPa`)X>@rYM`dnha$#&~dSP^FZ*CxIZXir$VRCL|WFSRJR4ObWb}=q6E-)-0XmoUNb2=|CXK8e3bz&}KZ*4DhbzyF9XLWgHZZI`5F)u|)R4qk8M=eEcWn*-5Z)9aHL3UwjY++()Y-x0PE(!`GBOpv^V`Xl0WeN&SNmL+aZ*m}Sa%pF2ZeeU7a%FIDb7^#Ma(N(QZ*FvDZgg`lAVqj|WpZv|Y#?M|bYXL4baNnKZe$>IXlZg}EpTCSba^04R6`(bZ)A0BWpf~MWprU_ZXk4MWodFCZ+C7WbY*gFb1ooLWn~~>Oi4pUPE$o-E(!'
CITATION_V100_B85 = 'V`gS8c4cyNX>V>iATcg7E-(shWpi_3XJtAdB1vW-d2e+fb#rAPbZBXFAaieKba!ELWh@|LX>?^EbZBXFAaZ4JZ*ysMZ*qAcVQyp~bZBKDVRLhDV`*V@Wn>^>a&&29Y-J#KXk~67aCKsAX>(|0WG*5KbZK;KWjY`tS7>E&WgtatWn*-5Z)9b2AVy(nY#>cxbaZ8Mb2=bJY-M9~a&Kg1EkSl+X>4I)X>4h9c_2q+Ze?;|Y-xI7bZKvHAZczOOl4tmZe?U3MM+d53So70Xm4_JItm~lEg)uLZE0+IEpB0LWpg?pB2H&@d1Y=OL}_JkA_^cNARuRHc4clYZeeX@b2=a*QFU))AXIf>ZXyaGAT1zfVQpz_c`a^XZDn&hAR<V0d2VPT3LqdLAZKZIWo|8QVQpn|Iv^rQZ((j{AWmp?bRr5MAT1zfVQpz_c`a^XZDn&hAR<(9VQwM{ARr(hXK8k2ZY^$MZDn&hAR<(9b#7-MPG@LoVIm43AT1zfVQpz_c`a^XZDn&hAR<F(X>MmC3LqdLAZKZIWo|8QVQpn|Iv^rLZ*FIAAXH&%AX8{*Zf7D2c4cyNX>V>iATcg5E-(smWpHnEX>@OLc`ajaWMw)aB4~7UaC15@FK20VXmw&PV{dIQbai2FZfA9QWo|GvF)=SiNmMOGK}Rh`Y-M9~a&Kg1EkSl+X>4I)X>4h9c_IpIX=7z>b7eXpO-WP='


@dataclass(frozen=True)
class Item:
    source: Path
    target: str
    category: str
    size: int


def hard(ok: object, message: str) -> None:
    if not ok:
        raise RuntimeError('V110_HARD_STOP: ' + str(message))


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def ref_text(b85: str) -> str:
    return base64.b85decode(b85.encode('ascii')).decode('utf-8')


def safe_relative(rel: str) -> str:
    hard('\\' not in rel and '\x00' not in rel, 'Unsafe path separator or NUL')
    path = PurePosixPath(rel)
    hard(rel and not path.is_absolute() and '..' not in path.parts,
         'Unsafe path: ' + rel)
    bad = {'01_data_real', '02_data_sim', 'groundtruth', 'evaluationdata'}
    for part in path.parts:
        low = part.lower()
        hard(not any(t in low for t in bad), 'Forbidden path: ' + rel)
        hard(low not in EXCLUDED_FOLDER_NAMES, 'Forbidden folder: ' + rel)
    return rel


def source_file(root: Path, rel: str) -> Path:
    safe_relative(rel)
    hard(not root.is_symlink(), 'Source root is symlink')
    here = root
    for component in PurePosixPath(rel).parts:
        here = here / component
        hard(not here.is_symlink(), 'Source symlink: ' + rel)
    hard(here.is_file(), 'Missing source: ' + rel)
    return here


def excluded_name(part: str) -> bool:
    return any(fragment in part.lower() for fragment in EXCLUDED_TOKENS)


def skipped_subpath(rel: PurePosixPath) -> bool:
    return (any(excluded_name(p) for p in rel.parts)
            or any(p.lower() in EXCLUDED_FOLDER_NAMES for p in rel.parts)
            or any('evaluationdata' in p.lower() or 'groundtruth' in p.lower()
                   for p in rel.parts))


def run_git(dest: Path, *args: str) -> str:
    env = dict(os.environ, GIT_OPTIONAL_LOCKS='0')
    proc = subprocess.run(['git', '-C', str(dest), *args], env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          encoding='utf-8', errors='replace', check=False)
    hard(proc.returncode == 0, 'git ' + ' '.join(args) + ': ' + proc.stderr[:250])
    return proc.stdout.strip()


def git_preflight(root: Path, dest: Path) -> list[str]:
    hard(root.is_dir() and dest.is_dir(), 'Required project/working-copy folder missing')
    hard(not dest.is_symlink(), 'Git worktree root must not be a symlink')
    hard(root.resolve() != dest.resolve() and root.resolve() not in dest.resolve().parents,
         'Source project must differ from Git release worktree')
    hard((dest / '.git').exists(), 'Release worktree has no .git')
    top = Path(run_git(dest, 'rev-parse', '--show-toplevel')).resolve()
    hard(top == dest.resolve(), 'Wrong Git worktree root: ' + str(top))
    hard(run_git(dest, 'branch', '--show-current') == 'main', 'Git branch must be main')
    url = run_git(dest, 'remote', 'get-url', 'origin').lower().rstrip('/').removesuffix('.git')
    hard(url.endswith(REPO.lower()), 'Git origin repository mismatch: ' + url)
    status = run_git(dest, 'status', '--porcelain=v1', '--untracked-files=all')
    hard(not status, 'Git worktree has uncommitted/untracked changes. Resolve them first: ' + status[:300])
    track_output = subprocess.run(['git', '-C', str(dest), 'ls-files', '-z'],
                                  env=dict(os.environ, GIT_OPTIONAL_LOCKS='0'),
                                  check=True, capture_output=True).stdout
    tracked = [p.decode('utf-8', 'strict') for p in track_output.split(b'\x00') if p]
    hard('README.md' in tracked and 'CITATION.cff' in tracked,
         'Expected v1.0.0 README/CITATION not tracked')
    hard('SHA256SUMS.txt' in tracked, 'Expected v1.0.0 SHA256SUMS not tracked')
    hard(all(not p.startswith('release_assets/') for p in tracked),
         'release_assets must not be tracked')
    hard((dest / '.gitignore').is_file() and '/release_assets/' in
         (dest / '.gitignore').read_text(encoding='utf-8'),
         'Missing /release_assets/ rule in .gitignore')
    return tracked


def read_old_assets(dest: Path) -> dict[str, str]:
    template = ref_text(README_V100_B85)
    found = dict(re.findall(r'\| `release_assets/([^`]+)` \| [\d,]+ \| `([a-f0-9]{64})` \|',
                            template))
    hard(len(found) == 15, 'v1.0.0 expected exactly 15 assets in attached README')
    asset_folder = dest / 'release_assets'
    hard(asset_folder.is_dir() and not asset_folder.is_symlink(),
         'Existing v1.0.0 release_assets directory missing')
    for name, locked in found.items():
        path = asset_folder / name
        hard(path.is_file() and not path.is_symlink(), 'Missing v1.0.0 asset: ' + name)
        hard(sha(path) == locked, 'v1.0.0 asset SHA mismatch: ' + name)
    return found


def select(root: Path) -> list[Item]:
    result: dict[str, Item] = {}

    def take(src: str, target: str, category: str) -> None:
        safe_relative(target)
        obj = source_file(root, src)
        size = obj.stat().st_size
        if size > SIZE_LIMIT and not target.startswith('release_assets/'):
            # Reversible, unique key for any oversized tracked artifact.
            target = 'release_assets/oversize__' + target.replace('/', '__')
        hard(target not in result, 'Output collision: ' + target)
        hard(size <= GITHUB_ASSET_LIMIT or not target.startswith('release_assets/'),
             'Asset > GitHub 2 GiB limit: ' + target)
        result[target] = Item(obj, target, category, size)

    scripts = root / '03_scripts'
    hard(scripts.is_dir(), 'Required 03_scripts/ folder missing')
    scripts_kept = 0
    for f in sorted(scripts.iterdir()):
        if f.is_file() and not f.is_symlink() and f.suffix.lower() in {'.py', '.m'} and not excluded_name(f.name):
            take('03_scripts/' + f.name, 'scripts/' + f.name, 'scripts')
            scripts_kept += 1
    hard(scripts_kept > 0 and any('35_github_pack_v110.py' in p for p in result),
         'Expected script 35 installation in source root')
    for src, dst in (('RUN_REGISTRY.md', 'records/RUN_REGISTRY.md'),
                     ('RULES.md', 'records/RULES.md'),
                     ('NUMBER_TRACE.md', 'records/NUMBER_TRACE.md')):
        take(src, dst, 'records')
    plan = root / '00_docs' / 'plan'
    hard(plan.is_dir(), 'Required 00_docs/plan folder missing')
    director = sorted(p for p in plan.glob('DIRECTOR_*.md') if p.is_file() and not p.is_symlink())
    hard(director, 'Missing 00_docs/plan/DIRECTOR_*.md')
    for p in director:
        if not excluded_name(p.name):
            take('00_docs/plan/' + p.name, 'records/' + p.name, 'records')
    for name, group in ((name, 'rev1') for name in REV1):
        add_results(name, group, root, take)
    for name, group in ((name, 'rev2') for name in REV2):
        add_results(name, group, root, take)
    for name in NEW_WEIGHTS:
        take('04_runs/' + name + '/best.pt',
             'release_assets/' + name + '_best.pt', 'new_weights')
    return [result[k] for k in sorted(result)]


def add_results(name: str, group: str, root: Path, take) -> None:
    base = root / '04_runs' / name
    hard(base.is_dir() and not base.is_symlink(), 'Required run folder missing: ' + str(base))
    count = 0
    for directory, subdirs, files in os.walk(base, followlinks=False):
        d = Path(directory)
        drel = d.relative_to(base)
        depth = len(drel.parts)
        subdirs[:] = sorted(v for v in subdirs
                            if depth < 2 and not skipped_subpath(PurePosixPath(v))
                            and not (d / v).is_symlink())
        for namepart in sorted(files):
            rel = drel / namepart
            if len(rel.parts) > 3 or skipped_subpath(PurePosixPath(rel.as_posix())):
                continue
            if (d / namepart).is_symlink() or (d / namepart).suffix.lower() not in RESULT_EXTS:
                continue
            target = 'results/' + group + '/' + name + '/' + rel.as_posix()
            take('04_runs/' + name + '/' + rel.as_posix(), target, group)
            count += 1
    hard(count > 0, 'Required run folder has no allowable results: ' + name)


def template_citation(today: datetime.date) -> str:
    original = ref_text(CITATION_V100_B85)
    hard(original.count('version: 1.0.0') == 1 and 'date-released:' not in original,
         'Unexpected attached CITATION template')
    return original.replace('version: 1.0.0',
                            'version: 1.1.0\ndate-released: ' + today.isoformat())


def make_readme(old_assets: dict[str, str], new_assets: dict[str, str], scripts: list[str]) -> str:
    t = ref_text(README_V100_B85)
    def replace_once(needle: str, value: str) -> None:
        nonlocal t
        hard(t.count(needle) == 1, 'README template anchor not unique: ' + needle[:80])
        t = t.replace(needle, value)
    t = t.replace('contact-drift augmentation', 'contact/gain perturbation augmentation')
    t = t.replace('preregistered', 'pre-specified and SHA-256 hash-locked (not deposited in a public registry)')
    replace_once('The sealed data and raw datasets are not distributed in this repository.',
        'Post hoc analyses (REV2) indicate that the benefit on measured data is associated with '
        'robustness to a global gain mismatch between simulation and the KTC2023 hardware. '
        'The sealed data and raw datasets are not distributed in this repository.')
    replace_once('https://zenodo.org/records/10418802. Download',
                 'https://zenodo.org/records/10986692 (version 3; corrected ground truth). Download')
    replace_once('The third-party KTC source is deliberately excluded from this repository.\n',
                 'The third-party KTC source is deliberately excluded from this repository.\n'
                 '- Correction: v1.0.0 mistakenly cited version 2 '
                 '(https://zenodo.org/records/10418802); all reported results used version 3.\n')
    replace_once('- `release_assets/`: excluded from Git history; release v1.0.0 contains checkpoints and contact libraries.',
                 '- `release_assets/`: excluded from Git history; v1.0.0 contains checkpoints and '
                 'contact libraries, and v1.1.0 adds four revision checkpoints.\n'
                 '- `results/rev1/`, `results/rev2/`: revision analysis tables, plots, and provenance (no raw datasets).')
    script_set = set(scripts)
    def choose(number: str, preferred: str) -> str:
        if preferred in script_set:
            return preferred
        prefix = re.compile(r'^' + re.escape(number) + r'[a-z]?_.*\.py$')
        matches = sorted(s for s in script_set if prefix.fullmatch(s))
        hard(bool(matches), 'Missing required main script family ' + number)
        return matches[0]
    revision_table = '''## Revision analyses (v1.1.0)

All REV1 and REV2 analyses are **post hoc**. New training baselines use seed 42;
comparisons that reuse the previously frozen models also retain their original
seeds 42, 43, and 44 where applicable. The label post hoc does not imply
registration in a public preregistration registry.

| Folder | Analysis | Type | Main script |
|---|---|---|---|
| `results/rev1/EAG_REV_A_*` | REV_A: OED re-analysis and statistics | Post hoc | `scripts/26_rev_stats.py` |
| `results/rev1/EAG_REV_B_*` | REV_B: level-conditioned (LC) and random-perturbation (PA) baselines | Post hoc, new training seed 42 | `scripts/27_rev_train.py` |
| `results/rev1/EAG_REV_C*` | REV_C: classical reference on masks and parity | Post hoc | `scripts/28_rev_classical_masks.py` |
| `results/rev1/EAG_REV_D_eval` | REV_D: evaluation including imputation, noise and timing | Post hoc | `scripts/30_rev_evaluate.py` |
| `results/rev1/EAG_REV_D2_detector` | REV_D2: fault detector | Post hoc | `scripts/30b_rev_detector.py` |
| `results/rev2/EAG_REV2_A_gain` | REV2_A: gain decomposition | Post hoc | `scripts/31c_rev2_gain_analysis_hf3.py` |
| `results/rev2/EAG_REV2_B_gainnorm` | REV2_B: inference-time gain normalisation | Post hoc | `scripts/32_rev2_gain_norm.py` |
| `results/rev2/EAG_REV2_C_*` | REV2_C: gain (GA) and gain+contact (GACA) training | Post hoc, new training seed 42 | `scripts/33_rev2_gain_train.py` |
| `results/rev2/EAG_REV2_D_stats` | REV2_D: GT v2/v3 sensitivity, all-background reference, BCa intervals, class-wise SSIM, pilot 2×2 and H2/G3 sensitivity | Post hoc | `scripts/34b_rev2_stats_hf2.py` |

The numbered script families for revisions are 26–30 (REV1) and 31–34 (REV2).
Generated fixes retain numbered suffixes while preserving earlier scripts.
'''
    for n, preferred in (('26','26_rev_stats.py'), ('27','27_rev_train.py'),
                         ('28','28_rev_classical_masks.py'), ('30','30_rev_evaluate.py'),
                         ('31','31c_rev2_gain_analysis_hf3.py'), ('32','32_rev2_gain_norm.py'),
                         ('33','33_rev2_gain_train.py'), ('34','34b_rev2_stats_hf2.py')):
        revision_table = revision_table.replace('scripts/' + preferred,
                                                'scripts/' + choose(n, preferred))
    if '30b_rev_detector.py' not in script_set:
        revision_table = revision_table.replace('scripts/30b_rev_detector.py',
                                                'scripts/' + choose('30','30_rev_evaluate.py'))
    replace_once('## Preregistration and checksums',
                 revision_table + '\n## Preregistration and checksums')
    weights = ['## Release assets (v1.0.0 and v1.1.0)', '',
               'Weights and FEM contact-response libraries are attached to GitHub releases, not committed as Git files.',
               'Verify each downloaded asset against its SHA-256 digest:', '',
               '| Asset | Release | SHA-256 |', '|---|---|---|']
    for name, digest in sorted(old_assets.items()):
        weights.append(f'| `release_assets/{name}` | v1.0.0 | `{digest}` |')
    for name, digest in sorted(new_assets.items()):
        weights.append(f'| `release_assets/{name}` | v1.1.0 | `{digest}` |')
    weights.extend(['', 'Automatically moved result files above 50 MB are listed in the release report and SHA256SUMS.txt.', ''])
    left = t.index('## v1.0.0 release assets')
    right = t.index('## Software versions', left)
    t = t[:left] + '\n'.join(weights) + '\n' + t[right:]
    replace_once('v1.0.0, https://github.com/', 'v1.1.0, https://github.com/')
    t = t.replace('\n\nA single-network architecture', '\n\nVersion: v1.1.0 (2026-11).\n\nA single-network architecture', 1)
    return t.rstrip() + '\n'


def changelog() -> str:
    return '''# Changelog

## v1.1.0 (2026-11)

- Added REV1 analyses: OED/statistics, LC/PA baselines, classical mask reference, parity, evaluation and fault detector.
- Added REV2 analyses: gain decomposition, inference-time normalisation, GA/GACA training and GT v2/v3 statistics.
- Corrected KTC2023 dataset link to Zenodo v3 (corrected ground truth); v1.0.0 mistakenly linked v2.
- Clarified that the sealed protocol was pre-specified and SHA-256 hash-locked, not registered in a public registry.
- Updated augmentation wording to contact/gain perturbation and added post hoc gain-mismatch interpretation.
- Added four checkpoints: LC, PA, GA and GACA (seed 42).
- Raw datasets, third-party KTC code and intermediate checkpoints remain excluded.

## v1.0.0

- Initial public release of the electrode-availability EIT code, selected results, reproduction metadata and model assets.
'''


def registry_with_appendix(source: Path, dest: Path) -> str:
    body = source.read_text(encoding='utf-8').rstrip() + '\n'
    prereg = dest / 'prereg'
    hard(prereg.is_dir(), 'Existing prereg/ directory missing')
    files = sorted(p for p in prereg.rglob('*') if p.is_file() and not p.is_symlink())
    hard(files, 'Existing prereg/ files missing')
    body += ('\n## GitHub v1.1.0 release appendix: preregistration SHA-256\n\n'
             'Added to the public release copy only; original project RUN_REGISTRY.md unchanged.\n\n'
             '| Released preregistration file | SHA-256 |\n|---|---|\n')
    for f in files:
        rel = f.relative_to(dest).as_posix()
        safe_relative(rel)
        body += f'| `{rel}` | `{sha(f)}` |\n'
    return body


def file_scan(paths: dict[str, Path | bytes]) -> tuple[dict[str, int], list[tuple[str, int]]]:
    totals = Counter({k: 0 for k in BAD_PATTERNS})
    scored = []
    for name, value in sorted(paths.items()):
        if Path(name).suffix.lower() not in TEXT_EXTS and name not in ('README.md', 'CHANGELOG.md'):
            continue
        local = Counter({k: 0 for k in BAD_PATTERNS})
        # Streaming with rolling carry catches patterns across chunk boundaries.
        chunks = [value] if isinstance(value, bytes) else None
        stream = None if chunks is not None else value.open('rb')
        try:
            previous = b''
            iterator = chunks if chunks is not None else iter(lambda: stream.read(4 * 1024 * 1024), b'')
            for chunk in iterator:
                combined = previous + chunk
                cutoff = max(0, len(combined) - 100)
                for label, pattern in BAD_PATTERNS.items():
                    local[label] += sum(m.start() < cutoff for m in pattern.finditer(combined))
                previous = combined[cutoff:]
            for label, pattern in BAD_PATTERNS.items():
                local[label] += len(pattern.findall(previous))
        finally:
            if stream is not None:
                stream.close()
        totals.update(local)
        scored.append((name, sum(local.values())))
    return dict(totals), sorted(scored, key=lambda x: (-x[1], x[0]))[:10]


def iter_asset_files(dest: Path, selected: dict[str, Item]):
    # Existing assets are ignored by Git. Include *all* existing files, as requested.
    folder = dest / 'release_assets'
    for directory, subdirs, files in os.walk(folder, followlinks=False):
        d = Path(directory)
        subdirs[:] = [s for s in subdirs if not (d / s).is_symlink()]
        for n in files:
            path = d / n
            hard(not path.is_symlink(), 'Symlink in release_assets: ' + str(path))
            rel = path.relative_to(dest).as_posix()
            safe_relative(rel)
            yield rel, path
    for rel, item in selected.items():
        if rel.startswith('release_assets/') and not (dest / rel).is_file():
            yield rel, item.source


def generate_manifest(dest: Path, tracked: list[str], selected: dict[str, Item],
                      written: dict[str, bytes], planned_assets: dict[str, str]) -> str:
    # All Git-tracked files plus all new files staged for tracking plus all assets.
    names = set(tracked) | {k for k in selected if not k.startswith('release_assets/')} | set(written)
    names.discard('SHA256SUMS.txt')
    names |= set(planned_assets)
    digests = {}
    for rel in sorted(names):
        safe_relative(rel)
        if rel in planned_assets:
            digests[rel] = planned_assets[rel]
        elif rel in written:
            digests[rel] = hashlib.sha256(written[rel]).hexdigest()
        elif rel in selected:
            digests[rel] = sha(selected[rel].source)
        else:
            file = dest / rel
            hard(file.is_file() and not file.is_symlink(), 'Tracked file missing: ' + rel)
            digests[rel] = sha(file)
    return ''.join(f'{v}  {k}\n' for k, v in digests.items())


def report(dry: bool, selected: list[Item], n_new: int, n_change: int,
           old_assets: dict[str, str], new_assets: dict[str, str],
           counts: dict[str, int], worst: list[tuple[str, int]],
           manifest_count: int, byte_total: int, oversized: list[str]) -> None:
    lines = ['=== EIT_EAG V110 REPORT ===',
             f'mode={"DRY_RUN" if dry else "PACK"} status=PASS publish=NOT_PERFORMED',
             f'project=EIT_EAG repo={REPO} branch=main history=PRESERVED',
             f'selected={len(selected)} added={n_new} updated={n_change} total_MiB={byte_total/1024**2:.2f}',
             f'families=scripts:{sum(i.category=="scripts" for i in selected)} records:{sum(i.category=="records" for i in selected)} rev1:{sum(i.category=="rev1" for i in selected)} rev2:{sum(i.category=="rev2" for i in selected)}',
             f'release_assets=v1.0.0_already_published:{len(old_assets)} v1.1.0_new:{len(new_assets)} oversized_moved:{len(oversized)}',
             'new_assets=' + ','.join(sorted(new_assets)),
             'oversized=' + (','.join(oversized[:3]) if oversized else 'none'),
             f'SHA256SUMS_entries={manifest_count} tracked_and_assets=YES',
             'git_clean_before=PASS source_read_only=PASS no_git_push=YES',
             'required_folders=PASS forbidden_paths=PASS assets_untracked=PASS',
             'copy_sha256=PASS report_only_text_scan=YES']
    lines.extend(f'  {label}={counts[label]}' for label in BAD_PATTERNS)
    lines.append('text_scan_top10:')
    lines.extend(f'  {n} {p}' for p, n in worst)
    lines.append('=== END V110 REPORT ===')
    hard(len(lines) <= 30, 'Internal REPORT line limit exceeded')
    print('\n'.join(lines), flush=True)


def ensure_safe_dest(dest: Path, rel: str) -> Path:
    safe_relative(rel)
    cur = dest
    for part in PurePosixPath(rel).parts:
        cur = cur / part
        hard(not cur.is_symlink(), 'Destination symlink: ' + rel)
    return cur


def copy_to_stage(source: Path, stage_file: Path, expected: str) -> None:
    stage_file.parent.mkdir(parents=True, exist_ok=True)
    with source.open('rb') as inp, stage_file.open('xb') as out:
        shutil.copyfileobj(inp, out, 4 * 1024 * 1024)
        out.flush()
        os.fsync(out.fileno())
    hard(sha(stage_file) == expected and sha(source) == expected,
         'Source/stage changed during copy: ' + str(source))


def pack(root: Path, dest: Path, dry: bool) -> None:
    tracked = git_preflight(root, dest)
    old_assets = read_old_assets(dest)
    entries = select(root)
    selected = {entry.target: entry for entry in entries}
    planned_hashes: dict[str, str] = {}
    for item in entries:
        planned_hashes[item.target] = sha(item.source)
    new_assets = {name+'_best.pt': planned_hashes['release_assets/'+name+'_best.pt']
                  for name in NEW_WEIGHTS}
    asset_hashes = {}
    for rel, f in iter_asset_files(dest, selected):
        hard(rel not in asset_hashes, 'Duplicate asset path: ' + rel)
        hash_value = planned_hashes[rel] if rel in selected else sha(f)
        if rel in selected and (dest / rel).exists():
            hard(sha(dest / rel) == hash_value, 'Existing v1.1.0 asset cannot be overwritten: ' + rel)
        asset_hashes[rel] = hash_value
    hard(len(asset_hashes) >= len(old_assets) + len(new_assets), 'Asset coverage missing')
    # Re-assert old release assets match frozen v1.0.0 references.
    hard(all(asset_hashes['release_assets/'+n] == h for n, h in old_assets.items()),
         'Existing release assets differ from published v1.0.0')
    generated = {
        'README.md': make_readme(old_assets, new_assets,
                                  [Path(k).name for k in selected if k.startswith('scripts/')]).encode('utf-8'),
        'CITATION.cff': template_citation(datetime.date.today()).encode('utf-8'),
        'CHANGELOG.md': changelog().encode('utf-8'),
        'records/RUN_REGISTRY.md': registry_with_appendix(root / 'RUN_REGISTRY.md', dest).encode('utf-8'),
    }
    text_to_scan: dict[str, Path | bytes] = {}
    for item in entries:
        if item.target in generated:
            continue
        text_to_scan[item.target] = item.source
    text_to_scan.update(generated)
    counts, worst = file_scan(text_to_scan)
    manifest = generate_manifest(dest, tracked, selected, generated, asset_hashes)
    generated['SHA256SUMS.txt'] = manifest.encode('utf-8')
    all_targets = set(selected) | set(generated)
    for target in all_targets:
        ensure_safe_dest(dest, target)
    changed: dict[str, tuple[Path | None, bytes | None, str]] = {}
    new_count = change_count = 0
    for name in sorted(all_targets):
        item = selected.get(name)
        body = generated.get(name)
        expect = hashlib.sha256(body).hexdigest() if body is not None else planned_hashes[name]
        current = dest / name
        if current.exists():
            hard(current.is_file(), 'Destination exists but is not a file: ' + name)
            old_digest = sha(current)
            if old_digest == expect:
                continue
            hard(not name.startswith('release_assets/'),
                 'Existing release asset overwrite forbidden: ' + name)
            change_count += 1
        else:
            new_count += 1
        changed[name] = (item.source if item else None, body, expect)
    oversized = sorted(i.target for i in entries if i.target.startswith('release_assets/oversize__'))
    # Total published bytes: old Git files + changed/new Git files + ALL assets.
    line_names = [line.split('  ', 1)[1] for line in manifest.splitlines()]
    total_bytes = len(generated['SHA256SUMS.txt']) + sum(
        len(generated[n]) if n in generated else
        selected[n].size if n in selected else (dest / n).stat().st_size
        for n in line_names)
    if dry:
        report(True, entries, new_count, change_count, old_assets, new_assets, counts,
               worst, len(manifest.splitlines()), total_bytes, oversized)
        return
    # Two-phase publication: prepare/verify *all* changed artifacts before altering the worktree.
    with tempfile.TemporaryDirectory(prefix='.EAG_v110_stage_', dir=dest.parent) as temp:
        stage = Path(temp)
        for name, (src, body, expected) in changed.items():
            candidate = stage / name
            candidate.parent.mkdir(parents=True, exist_ok=True)
            if body is not None:
                with candidate.open('xb') as fd:
                    fd.write(body)
                    fd.flush()
                    os.fsync(fd.fileno())
                hard(sha(candidate) == expected, 'Generated stage SHA mismatch: ' + name)
            else:
                copy_to_stage(src, candidate, expected)
        hard(not run_git(dest, 'status', '--porcelain=v1', '--untracked-files=all'),
             'Concurrent Git worktree change detected')
        for name, (_, _, expected) in changed.items():
            target = ensure_safe_dest(dest, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(stage / name, target)
            hard(sha(target) == expected, 'Installed file SHA mismatch: ' + name)
    # Verify each manifest line, excluding SHA256SUMS.txt itself.
    for line in manifest.splitlines():
        digest, rel = line.split('  ', 1)
        target = ensure_safe_dest(dest, rel)
        hard(target.is_file() and sha(target) == digest, 'Manifest audit mismatch: ' + rel)
    for item in entries:
        hard(sha(item.source) == planned_hashes[item.target],
             'Source file modified during packaging: ' + str(item.source))
    report(False, entries, new_count, change_count, old_assets, new_assets,
           counts, worst, len(manifest.splitlines()), total_bytes, oversized)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true', help='Plan and validate without writes')
    args = parser.parse_args()
    pack(ROOT, DEST, args.dry_run)


if __name__ == '__main__':
    try:
        main()
    except Exception as ex:
        print('V110_HARD_STOP status=FAIL reason=' + str(ex), file=sys.stderr, flush=True)
        sys.exit(2)
