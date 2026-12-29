from sklearn.linear_model import LogisticRegression

# [number of links, number of spam words]
x = [[0, 0], [0, 1], [1, 0], [1, 1], [0, 2], [2, 0], [1, 2], [2, 1],
     [3, 4], [4, 3], [5, 5], [4, 6], [6, 4], [7, 7], [3, 5], [8, 6]]

# 0 = Not Spam, 1 = Spam
y = [0, 0, 0, 0, 0, 0, 0, 0,
     1, 1, 1, 1, 1, 1, 1, 1]

model = LogisticRegression()
model.fit(x, y)

print("Coefficient:", model.coef_[0])
print("Intercept:", model.intercept_[0])

new_data = [[4, 5]]
prediction = model.predict(new_data)
probability = model.predict_proba(new_data)[0][1]

print("Probability of Spam:", round(probability, 3))

if prediction[0] == 1:
    print("Result: Spam")
else:
    print("Result: Not Spam")