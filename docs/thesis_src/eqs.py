"""Editable Word math. Run from docs/thesis_src."""
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile
from lxml import etree

EQ = {
    '1.1': r'e_{ji}=\mathbf a^\top\mathrm{LeakyReLU}(f_L(\mathbf h_j)+f_R(\mathbf h_i))',
    '1.2': r'\alpha_{ji}=\frac{\exp(e_{ji})}{\sum_{u\in\mathcal N_{\mathrm{in}}(i)}\exp(e_{ui})}',
    '1.3': r'\mathbf o_i=\mathbf b+\sum_{j\in\mathcal N_{\mathrm{in}}(i)}\alpha_{ji}f_L(\mathbf h_j)',
    '1.4': r'\mathbf h^{\mathrm{JK}}_i=\mathbf W_{\mathrm{JK}}[\mathbf h_i^{(1)}\Vert\cdots\Vert\mathbf h_i^{(L)}]+\mathbf b_{\mathrm{JK}}',
    '1.5': r'\pi(t,v,x)=\begin{cases}1/p&x=t\\1&d(t,x)=1\\1/q&d(t,x)=2\end{cases}',
    '1.6': r'\mathbf p=\alpha\mathbf P^\top\mathbf p+(1-\alpha)\mathbf e',
    '1.7': r'\mathrm{RWPE}(i)=[(\mathbf P^k)_{ii}]_{k=1}^{K},\qquad \mathbf P=\mathbf D^{-1}\mathbf A',
    '1.8': r'\mathcal L=\sum_j\left(\frac{\mathcal L_j}{2\sigma_j^2}+\log\sigma_j\right)',
    '1.9': r'\mathrm{Hit@}k=\frac1N\sum_{i=1}^{N}\mathbf1(r_i\le k),\quad \mathrm{MRR}=\frac1N\sum_{i=1}^{N}\frac1{r_i}',
    '1.10': r'\mathrm{F1}_{\mathrm{macro}}=\frac1C\sum_{c=1}^{C}\frac{2TP_c}{2TP_c+FP_c+FN_c},\quad \mathrm{AP}=\sum_j(R_j-R_{j-1})P_j',
    '3.1': r'G(t_c)=(V,E),\qquad E_{\mathrm{obs}}=\{e:t(e)<t_c\}',
    '3.2': r'\mathbf x_{v,t}=[\tilde{\mathbf x}_{v,t}\Vert\mathbf m_{v,t}]',
    'telemetry': r'd=\max(1.4826\,\mathrm{MAD},\,0.01|\mu|,\,10^{-9}),\quad z_{\mathrm{tel}}=\min\left(30,\frac{|x-\mu|}{d}\right)',
    '3.3': r'\mathrm{RWPE}(i)=[(\mathbf P_{\mathrm{call}}^k)_{ii}\Vert(\mathbf P_{\mathrm{sym}}^k)_{ii}]_{k=1}^{16}',
    '3.4': r'\mathbf p_c=\alpha\mathbf P_\beta^\top\mathbf p_c+(1-\alpha+\alpha\,\mathbf d^\top\mathbf p_c)\mathbf e_c',
    '3.5': r'e_{ji}=\mathbf a^\top\mathrm{LeakyReLU}(f_L(\mathbf h_j)+f_R(\mathbf h_i)+\mathbf W_E\mathbf r_{ji})',
    'u_res': r'\mathbf h^{(\ell+1)}=\mathrm{LayerNorm}(\mathbf h^{(\ell)}+\mathrm{ELU}(\mathrm{GATv2}(\mathbf h^{(\ell)},E,\mathbf R)))',
    '3.6': r'E^{+}=E\cup\{(i,v_\ast),(v_\ast,i):i\in V\},\qquad \mathbf h_{v_\ast}^{(0)}=\mathbf u_\ast',
    '3.7': r'\mathcal L_i=-\log\frac{\exp(s_{c^\ast})}{\sum_{a\in\mathcal C_i}\exp(s_a)}',
    'p1_norm': r'\tilde z_m(x)=\frac{z_m(x)-\mu_m}{d_m},\qquad d_m=\begin{cases}\sigma_m&\sigma_m>10^{-8}\\1&\sigma_m\le10^{-8}\end{cases}',
    '3.8': r's(x)=\sum_{m\in\mathcal M}w_m\tilde z_m(x),\qquad w_m\ge0',
    '3.9': r'\mathbf z_{\mathrm{Dense}}=\mathbf W_2\,\mathrm{Dropout}_{0.10}(\mathrm{ELU}(\mathbf W_1\mathbf u+\mathbf b_1))+\mathbf b_2',
    'gate1': r's_i=g\,\tilde z_{i,G}+(1-g)\tilde z_{i,R},\qquad g=\mathrm{sigmoid}(b)',
    'u_gate': r'g_i=\mathrm{sigmoid}(\mathbf v^\top\mathbf m_i+b),\qquad s_i=g_i\tilde z_{i,G}+(1-g_i)\tilde z_{i,R}',
    'gate3': r'\boldsymbol\pi_i=\mathrm{softmax}(\mathbf W\mathbf m_i+\mathbf b),\qquad s_i=\sum_m\pi_{i,m}\tilde z_{i,m}',
    'temperature': r'p_j(T)=\mathrm{softmax}(\mathbf z/T)_j,\qquad T^\ast=\arg\min_{T>0}\mathrm{NLL}_{\mathrm{OOF}}(T)',
    'ece': r'\mathrm{ECE}=\sum_{b=1}^{10}\frac{|B_b|}{N}\left|\mathrm{acc}(B_b)-\mathrm{conf}(B_b)\right|',
    '3.11': r'\gamma^\ast=\arg\max_{\gamma:\mathrm{Acc}_{\mathrm{fit}}(\gamma)\ge0.70}\mathrm{Cov}_{\mathrm{fit}}(\gamma)',
    'tp_max': r's_i=\max_{(j,t)\in\mathcal O_i}\frac{|x_{ijt}-\mu_{ij}|}{d_{ij}}',
}


def main():
    Path('eqs.md').write_text('\n\n'.join('$$'+v+'$$' for v in EQ.values()), encoding='utf8')
    subprocess.run(['pandoc', 'eqs.md', '-o', 'eqs.docx'], check=True)
    ns = {'m': 'http://schemas.openxmlformats.org/officeDocument/2006/math'}
    with ZipFile('eqs.docx') as z:
        root = etree.fromstring(z.read('word/document.xml'))
    nodes = root.xpath('//m:oMathPara/m:oMath', namespaces=ns)
    if len(nodes) != len(EQ):
        raise ValueError(f'Pandoc converted {len(nodes)}/{len(EQ)} display equations')
    values = {}
    for key, node in zip(EQ, nodes, strict=True):
        if '$' in ''.join(node.itertext()):
            raise ValueError(f'Literal TeX found in {key}')
        values[key] = re.sub(r' xmlns:[\w]+="[^"]+"', '', etree.tostring(node, encoding='unicode'))
    Path('eqs.json').write_text(json.dumps(values, ensure_ascii=False), encoding='utf8')


if __name__ == '__main__':
    main()
