from predicao import ROOT, predict, Image, np, CLASSES
import json
r=json.loads((ROOT/'metricas.json').read_text())
assert len(r['runs'])==4 and r['valid']==max(a['valid'] for a in r['runs'])
assert len(r['matrices'])==len(CLASSES)
assert all(np.sum(m)==64 for m in r['matrices'])
scores,cam=predict(Image.fromarray(np.arange(128*96,dtype=np.uint8).reshape(128,96)))
assert list(scores)==CLASSES and all(0<=s<=1 for s in scores.values())
assert cam.shape==(96,96) and np.isfinite(cam).all()
print('OK | seleção, dimensões, inferência e Grad-CAM')
