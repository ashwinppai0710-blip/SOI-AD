from sklearn.linear_model import LogisticRegression

# [amount in thousand rupees, distance from home in km]
x = [[1, 2], [2, 5], [5, 3], [3, 10], [8, 8], [10, 4], [4, 1], [12, 15],
     [60, 300], [80, 500], [45, 250], [90, 700], [70, 450], [100, 900], [55, 350], [75, 600]]

# 0 = Genuine, 1 = Fraud
y = [0, 0, 0, 0, 0, 0, 0, 0,
     1, 1, 1, 1, 1, 1, 1, 1]

model = LogisticRegression()
model.fit(x, y)

print("Coefficient:", model.coef_[0])
print("Intercept:", model.intercept_[0])

new_data = [[65, 400]]
prediction = model.predict(new_data)
probability = model.predict_proba(new_data)[0][1]

print("Probability of Fraud:", round(probability, 3))

if prediction[0] == 1:
    print("Result: Fraud")
else:
    print("Result: Genuine")