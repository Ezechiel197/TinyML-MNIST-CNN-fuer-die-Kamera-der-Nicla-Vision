# Live MNIST digit classification: the centre square of each camera frame goes through mnist_cnn.tflite.
import csi
import time
import ml
from ml.preprocessing import Normalization

# Side of the classified centre square in QVGA pixels; the model input is 28x28, ml scales it down.
ROI_SIZE = 160

csi0 = csi.CSI()
csi0.reset()
csi0.pixformat(csi.GRAYSCALE)
csi0.framesize(csi.QVGA)
csi0.snapshot(time=2000)

model = ml.Model("mnist_cnn_Pruned.tflite")
print(model)

roi = ((320 - ROI_SIZE) // 2, (240 - ROI_SIZE) // 2, ROI_SIZE, ROI_SIZE)
norm = Normalization(roi=roi)

clock = time.clock()
while True:
    clock.tick()
    img = csi0.snapshot()
    scores = model.predict([norm(img)])[0].flatten().tolist()
    best = scores.index(max(scores))

    # Drawn after predict so the overlay never reaches the model input
    img.draw_rectangle(roi, color=0)
    img.draw_string((roi[0], roi[1] - 20), "%s  %d%%" % (model.labels[best], scores[best] * 100), color=0, scale=2)
    print("%.1f fps  Ziffer: %s (%.2f)" % (clock.fps(), model.labels[best], scores[best]))
