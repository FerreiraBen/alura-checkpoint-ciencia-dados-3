import json
import streamlit as st
import matplotlib.pyplot as plt
from predicao import ROOT, Image, prepare, predict

st.set_page_config(page_title='Atlas | HBFMID',layout='wide')
meta=json.loads((ROOT/'metricas.json').read_text())
t=meta['threshold']
st.caption('ATLAS   /   VISÃO COMPUTACIONAL     •     HBFMID')
st.title('Classificação de radiografias')
st.warning('Demonstração acadêmica sem validação clínica. Use somente imagens anonimizadas da base. Não use para diagnóstico.')
a,b,c=st.columns(3)
a.metric('Rede selecionada',{'Transfer':'ResNet-18','ResidualNet':'CNN residual','Net':'CNN compacta'}[meta['model']])
b.metric('F1 micro · teste',f"{meta['micro avg']['f1-score']:.1%}")
c.metric('Limiar global',f'{t:.2f}')
upload=st.file_uploader('Radiografia de teste · JPG ou PNG',type=['jpg','jpeg','png'])
if upload:
    try:
        im=Image.open(upload)
        im.load()
    except (OSError,ValueError,Image.DecompressionBombError):
        st.error('Imagem inválida. Selecione outro arquivo.')
        st.stop()
    scores,cam=predict(im)
    ranking=sorted(scores,key=scores.get,reverse=True)
    selected=[k for k in ranking if scores[k]>=t]
    st.subheader('Acima do limiar')
    st.write(', '.join(selected) or 'Nenhuma classe atingiu o limiar. Isso não indica ausência de fratura.')
    if 'Healthy' in selected and len(selected)>1:
        st.warning('Saídas conflitantes. A rede marcou Healthy e ao menos uma classe de fratura.')
    left,right=st.columns([3,2])
    with left:
        fig,axes=plt.subplots(1,2,figsize=(8,4))
        for ax,title in zip(axes,['Entrada normalizada','Grad-CAM']):
            ax.imshow(prepare(im),cmap='gray',vmin=-1,vmax=1)
            ax.axis('off')
            ax.set_title(title)
        axes[1].imshow(cam,cmap='inferno',alpha=.48,vmin=0,vmax=1)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(f'Mapa da maior pontuação ({ranking[0]}). Cores claras indicam maior contribuição positiva para a saída. O mapa não delimita lesões.')
    with right:
        st.dataframe([{'Classe':k,'Escore':round(scores[k],4),'Selecionada':k in selected} for k in ranking],hide_index=True)
        st.caption('Saídas sigmoides independentes. Os escores não são probabilidades clínicas calibradas.')
else:
    st.info('Selecione uma imagem para comparar a entrada com o mapa de ativação e consultar os dez escores.')
with st.expander('Como interpretar o experimento'):
    st.write('O modelo foi escolhido pelo F1 micro de validação. O teste possui 64 imagens e não contém exemplos Linear ou Segmental. A resolução de 96 × 96 pode ocultar detalhes.')
