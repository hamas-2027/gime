import pandas as pd
from mlxtend.preprocessing import TransactionEncoder 
from mlxtend.frequent_patterns import apriori, association_rules 

# Step 1: Load dataset
df = pd.read_csv('Groceries_dataset.csv')
print(df)
df.info()
print(df['itemDescription'].nunique())
print(df['itemDescription'].value_counts())


# Step 2: Convert data to list of transactions
transactions = df.groupby(['Member_number', 'Date'])['itemDescription'].apply(list).tolist()
# print(transactions)
print(len(transactions))

# Step 3: Encode transactions
te = TransactionEncoder() #call TransactionEncoder to create an instance
te_data = te.fit(transactions).transform(transactions) #transform the transactions into a one-hot encoded format
df_encoded = pd.DataFrame(te_data, columns=te.columns_) #convert the encoded data into a DataFrame

print(df_encoded)


# Step 4: Apply Apriori algorithm

frequent_itemsets = apriori(df_encoded, min_support=0.001, use_colnames=True)
print(frequent_itemsets.sort_values(by= "support",ascending=False))

# Step 5: Generate association rules
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.1)
print(rules)

rules = rules.sort_values(['confidence', 'lift'], ascending =[False, False])

print(rules[['antecedents', 'consequents', 'support', 'confidence']].head())




