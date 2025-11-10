import joblib
import pandas as pd

clf = joblib.load('model.pkl')

examples = [
    [32.0, 35.0, 1012.5, 2.0],
    [18.0, 90.0, 1006.0, 1.5],
    [22.0, 50.0, 1015.0, 12.0],
    [25.0, 30.0, 1018.0, 3.0]
]

df = pd.DataFrame(examples, columns=['Temperature','Humidity','Pressure','WindSpeed'])
preds = clf.predict(df)
for inp, p in zip(examples, preds):
    print(f'Input: {inp} => Predicted Weather: {p}')
