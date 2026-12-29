from sklearn.linear_model import LogisticRegression

# [months as customer, number of complaints]
x = [[36, 0], [48, 1], [24, 0], [60, 1], [30, 1], [42, 0], [20, 1], [55, 2],
     [2, 4], [5, 3], [8, 5], [3, 2], [12, 4], [6, 6], [10, 3], [4, 5]]

# 0 = Stay, 1 = Leave
y = [0, 0, 0, 0, 0, 0, 0, 0,
     1, 1, 1, 1, 1, 1, 1, 1]

model = LogisticRegression()
model.fit(x, y)

print("Coefficient:", model.coef_[0])
print("Intercept:", model.intercept_[0])

new_data = [[7, 4]]
prediction = model.predict(new_data)
probability = model.predict_proba(new_data)[0][1]

print("Probability of Leave:", round(probability, 3))

if prediction[0] == 1:
    print("Result: Leave")
else:
    print("Result: Stay")