from MONGODBGET import get_database
dbname = get_database()
collection_name = dbname["asd"]
item_1 = {
  "_id" : "U1IT00006",
  "item_name" : "Stove",
  "Heating" : 1000,
  "batch_number" : "RR450020FRG",
  "price" : 340,
  "category" : "kitchen appliance"
}

from dateutil import parser
expiry_date = '2024-02-20T00:00:00.000Z'
expiry = parser.parse(expiry_date)
item_3 = {
  "item_name" : "Bread",
  "quantity" : 2,
  "ingredients" : "all-purpose flour",
  "expiry_date" : expiry
}
collection_name.insert_one(item_3)

collection_name.insert_one(item_1)

# Get the database using the method we defined in pymongo_test_insert file
from MONGODBGET import get_database
from pandas import DataFrame

dbname = get_database()

# Retrieve a collection named "user_1_items" from database
collection_name = dbname["asd"]

item_details = collection_name.find()
for item in item_details:
    # convert the dictionary objects to dataframe
    items_df = DataFrame(item_details)

    # see the magic
    print(items_df)