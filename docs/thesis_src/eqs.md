$$e_{ji}=\mathbf a^\top\mathrm{LeakyReLU}(f_L(\mathbf h_j)+f_R(\mathbf h_i))$$

$$\alpha_{ji}=\frac{\exp(e_{ji})}{\sum_{u\in\mathcal N_{\mathrm{in}}(i)}\exp(e_{ui})}$$

$$\mathbf o_i=\mathbf b+\sum_{j\in\mathcal N_{\mathrm{in}}(i)}\alpha_{ji}f_L(\mathbf h_j)$$

$$\mathbf h^{\mathrm{JK}}_i=\mathbf W_{\mathrm{JK}}[\mathbf h_i^{(1)}\Vert\cdots\Vert\mathbf h_i^{(L)}]+\mathbf b_{\mathrm{JK}}$$

$$\pi(t,v,x)=\begin{cases}1/p&x=t\\1&d(t,x)=1\\1/q&d(t,x)=2\end{cases}$$

$$\mathbf p=\alpha\mathbf P^\top\mathbf p+(1-\alpha)\mathbf e$$

$$\mathrm{RWPE}(i)=[(\mathbf P^k)_{ii}]_{k=1}^{K},\qquad \mathbf P=\mathbf D^{-1}\mathbf A$$

$$\mathcal L=\sum_j\left(\frac{\mathcal L_j}{2\sigma_j^2}+\log\sigma_j\right)$$

$$\mathrm{Hit@}k=\frac1N\sum_{i=1}^{N}\mathbf1(r_i\le k),\quad \mathrm{MRR}=\frac1N\sum_{i=1}^{N}\frac1{r_i}$$

$$\mathrm{F1}_{\mathrm{macro}}=\frac1C\sum_{c=1}^{C}\frac{2TP_c}{2TP_c+FP_c+FN_c},\quad \mathrm{AP}=\sum_j(R_j-R_{j-1})P_j$$

$$G(t_c)=(V,E),\qquad E_{\mathrm{obs}}=\{e:t(e)<t_c\}$$

$$\mathbf x_{v,t}=[\tilde{\mathbf x}_{v,t}\Vert\mathbf m_{v,t}]$$

$$d=\max(1.4826\,\mathrm{MAD},\,0.01|\mu|,\,10^{-9}),\quad z_{\mathrm{tel}}=\min\left(30,\frac{|x-\mu|}{d}\right)$$

$$\mathrm{RWPE}(i)=[(\mathbf P_{\mathrm{call}}^k)_{ii}\Vert(\mathbf P_{\mathrm{sym}}^k)_{ii}]_{k=1}^{16}$$

$$\mathbf p_c=\alpha\mathbf P_\beta^\top\mathbf p_c+(1-\alpha+\alpha\,\mathbf d^\top\mathbf p_c)\mathbf e_c$$

$$e_{ji}=\mathbf a^\top\mathrm{LeakyReLU}(f_L(\mathbf h_j)+f_R(\mathbf h_i)+\mathbf W_E\mathbf r_{ji})$$

$$\mathbf h^{(\ell+1)}=\mathrm{LayerNorm}(\mathbf h^{(\ell)}+\mathrm{ELU}(\mathrm{GATv2}(\mathbf h^{(\ell)},E,\mathbf R)))$$

$$E^{+}=E\cup\{(i,v_\ast),(v_\ast,i):i\in V\},\qquad \mathbf h_{v_\ast}^{(0)}=\mathbf u_\ast$$

$$\mathcal L_i=-\log\frac{\exp(s_{c^\ast})}{\sum_{a\in\mathcal C_i}\exp(s_a)}$$

$$\tilde z_m(x)=\frac{z_m(x)-\mu_m}{d_m},\qquad d_m=\begin{cases}\sigma_m&\sigma_m>10^{-8}\\1&\sigma_m\le10^{-8}\end{cases}$$

$$s(x)=\sum_{m\in\mathcal M}w_m\tilde z_m(x),\qquad w_m\ge0$$

$$\mathbf z_{\mathrm{Dense}}=\mathbf W_2\,\mathrm{Dropout}_{0.10}(\mathrm{ELU}(\mathbf W_1\mathbf u+\mathbf b_1))+\mathbf b_2$$

$$s_i=g\,\tilde z_{i,G}+(1-g)\tilde z_{i,R},\qquad g=\mathrm{sigmoid}(b)$$

$$g_i=\mathrm{sigmoid}(\mathbf v^\top\mathbf m_i+b),\qquad s_i=g_i\tilde z_{i,G}+(1-g_i)\tilde z_{i,R}$$

$$\boldsymbol\pi_i=\mathrm{softmax}(\mathbf W\mathbf m_i+\mathbf b),\qquad s_i=\sum_m\pi_{i,m}\tilde z_{i,m}$$

$$p_j(T)=\mathrm{softmax}(\mathbf z/T)_j,\qquad T^\ast=\arg\min_{T>0}\mathrm{NLL}_{\mathrm{OOF}}(T)$$

$$\mathrm{ECE}=\sum_{b=1}^{10}\frac{|B_b|}{N}\left|\mathrm{acc}(B_b)-\mathrm{conf}(B_b)\right|$$

$$\gamma^\ast=\arg\max_{\gamma:\mathrm{Acc}_{\mathrm{fit}}(\gamma)\ge0.70}\mathrm{Cov}_{\mathrm{fit}}(\gamma)$$

$$s_i=\max_{(j,t)\in\mathcal O_i}\frac{|x_{ijt}-\mu_{ij}|}{d_{ij}}$$