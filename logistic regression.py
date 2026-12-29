from sklearn.linear_model import LogisticRegression

# Hours studied
x = [[1], [1.5], [2], [2.5], [3], [3.5], [4], [4.5],
     [5], [5.5], [6], [6.5], [7], [7.5], [8], [9]]

# 0 = Fail, 1 = Pass
y = [0, 0, 0, 0, 0, 0, 0, 1,
     0, 1, 1, 1, 1, 1, 1, 1]

model = LogisticRegression()
model.fit(x, y)

print("Coefficient:", model.coef_[0])
print("Intercept:", model.intercept_[0])

new_data = [[5]]
prediction = model.predict(new_data)
probability = model.predict_proba(new_data)[0][1]

print("Probability of Pass:", round(probability, 3))

if prediction[0] == 1:
    print("Result: Pass")
else:
    print("Result: Fail")