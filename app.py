from flask import Flask, render_template, request
import joblib

app = Flask(__name__)
model_iris = joblib.load('model_voting.pkl')
model_balance = joblib.load('model_voting_balance.pkl')

KET = {'L': 'Timbangan miring ke kiri', 'B': 'Seimbang', 'R': 'Timbangan miring ke kanan'}

@app.route('/', methods=['GET', 'POST'])
def index():
    hasil = None
    dataset = request.form.get('dataset', 'iris')
    if request.method == 'POST':
        try:
            if dataset == 'iris':
                data = [[float(request.form[k]) for k in ('sl', 'sw', 'pl', 'pw')]]
                hasil = model_iris.predict(data)[0]
            else:
                data = [[float(request.form[k]) for k in ('lw', 'ld', 'rw', 'rd')]]
                pred = model_balance.predict(data)[0]
                hasil = pred + ' - ' + KET[pred]
        except (ValueError, KeyError):
            hasil = 'Input tidak valid'
    return render_template('index.html', hasil=hasil, dataset=dataset)

if __name__ == '__main__':
    app.run(debug=True)