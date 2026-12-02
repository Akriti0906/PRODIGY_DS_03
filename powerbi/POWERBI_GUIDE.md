# Power BI dashboard banane ki guide (DS_03 Lead Scoring)

Data files `powerbi/data` folder me tayyar hain (real data + tumhare model ke scores). Tumhe sirf Power BI me import karke charts lagane hain. Time: lagbhag 30 minute.

## Step 0: Power BI Desktop install
Microsoft Store kholo, "Power BI Desktop" search karo, Install karo (free).

## Step 1: Data import
1. Power BI Desktop kholo. **Home > Get data > Text/CSV**.
2. In 6 files ko ek-ek karke load karo (`powerbi/data` folder se). Har baar **Load** dabao:
   `customers_scored.csv`, `kpis.csv`, `model_comparison.csv`, `feature_importance.csv`, `group_rates.csv`, `cost_benefit.csv`
3. Right side **Data** panel me 6 tables dikhni chahiye.
4. Sirf ek cheez check karo: `customers_scored` me `score` ek **Decimal number** ho (Table view me column select karo, upar Data type).

> Zaroori: `customers_scored` me **split** column hai: `Train` ya `Test`. Model ke asli results sirf **Test** customers par hote hain (jo model ne seekhte waqt nahi dekhe). Isliye neeche ke measures me `split = "Test"` lagaya hai.

## Step 2: Measures (DAX)
`customers_scored` table select karo > **Home > New measure**. Neeche ke measures ek-ek karke paste karo:

```
Customers = COUNTROWS(customers_scored)

Subscribe Rate % =
DIVIDE(CALCULATE(COUNTROWS(customers_scored), customers_scored[actual] = "Subscribed"), [Customers])

Test Customers =
CALCULATE(COUNTROWS(customers_scored), customers_scored[split] = "Test")

Test Subscribers =
CALCULATE(COUNTROWS(customers_scored), customers_scored[split] = "Test", customers_scored[actual] = "Subscribed")

Flagged Calls =
CALCULATE(COUNTROWS(customers_scored), customers_scored[split] = "Test", customers_scored[decision] = "CALL")

True Positives =
CALCULATE(COUNTROWS(customers_scored), customers_scored[split] = "Test", customers_scored[result] = "True positive")

True Negatives =
CALCULATE(COUNTROWS(customers_scored), customers_scored[split] = "Test", customers_scored[result] = "True negative")

Precision = DIVIDE([True Positives], [Flagged Calls])
Recall = DIVIDE([True Positives], [Test Subscribers])
Accuracy = DIVIDE([True Positives] + [True Negatives], [Test Customers])
Fewer Calls % = 1 - DIVIDE([Flagged Calls], [Test Customers])
```

Har measure ke baad Format me Percentage ya Decimal chuno (Precision, Recall, Accuracy: Percentage ya 3 decimals).

**Sahi jawab jo aane chahiye:** Customers 4,521; Subscribe Rate 11.5%; Test Customers 905; Flagged Calls 202; True Positives 46; Precision 0.228; Recall 0.442; Accuracy 0.764; Fewer Calls 77.7%.
Agar alag aaye, to `split` ya `result` ki spelling check karo.

## Step 3: Business value ke sliders
1. **Modeling > New parameter > Numeric range**:
   - Name: `Call Cost`, Min 0, Max 20, Increment 0.5, Default 5, "Add slicer" tick.
   - Dobara: Name: `Deposit Profit`, Min 0, Max 200, Increment 5, Default 60, "Add slicer" tick.
2. Do naye measures (`customers_scored` me):
```
Profit Call Everyone =
[Test Subscribers] * 'Deposit Profit'[Deposit Profit Value] - [Test Customers] * 'Call Cost'[Call Cost Value]

Profit Call Flagged Only =
[True Positives] * 'Deposit Profit'[Deposit Profit Value] - [Flagged Calls] * 'Call Cost'[Call Cost Value]
```
Default (5 aur 60) par: Everyone = 1,715, Flagged only = 1,750.

## Step 4: Pages banao (har page ek tab)
Report ke neeche **+** se naye pages banao aur ye naam do.

**Page 1: Overview**
- 4 **Card** visuals: `Customers`, `Subscribe Rate %`, `Flagged Calls`, `Fewer Calls %`.
- **Clustered bar chart**: Axis = `customers_scored[actual]`, Values = Count of `customer_id`. (Dikhata hai ki zyaadatar log "no" bolte hain.)
- Title: "Bank Term-Deposit Lead Scoring".

**Page 2: Insights**
- **Slicer**: `group_rates[dimension]` (Style: Dropdown, single select).
- **Bar chart**: Axis = `group_rates[group]`, Values = `group_rates[subscribe_rate_pct]` (Average). Sort by value descending.
- **Table**: group, customers, subscribed, subscribe_rate_pct.

**Page 3: Model results**
- **Clustered bar**: Axis = `model_comparison[Model]`, Values = Precision, Recall, F1.
- **Matrix** (confusion matrix): Rows = `customers_scored[actual]`, Columns = `customers_scored[decision]`, Values = Count of `customer_id`. Is visual ke liye **Filters on this visual** me `split` = `Test` lagao. (645 / 156 / 58 / 46 dikhna chahiye.)
- **Bar chart**: Axis = `feature_importance[feature]`, Values = `feature_importance[importance]`.
- Cards: `Precision`, `Recall`, `Accuracy`.

**Page 4: Business value**
- Dono slicers (Call Cost, Deposit Profit).
- **Clustered column chart** ya 2 Card: `Profit Call Everyone` aur `Profit Call Flagged Only`.
- Slider hilao: jab call cost 4.95 se kam hogi to "call everyone" jeetega, upar hogi to "flagged only".

**Page 5: Lead list**
- **Slicers**: `decision`, `job`, `month`, `split` (split me Test chuno).
- **Table**: `customer_id`, `score`, `decision`, `age`, `job`, `contact`, `month`, `balance`, `poutcome`. `score` par click karke descending sort karo.

## Step 5: Look (sunder dikhane ke liye)
- **View > Themes**: koi green/neutral theme chuno ya custom green (#1F5C4D) lagao, taaki Streamlit dashboard se match kare.
- Har visual ko title do. Zyaada rang mat use karo.
- File ko **Save** karo: `DS03_LeadScoring.pbix`.

## Step 6: Demo me kya bolna hai
- "Wahi data aur wahi model, bas ye Power BI me business users ke liye dashboard hai."
- "Streamlit app me koi bhi naya customer score kar sakte hain. Power BI me existing customers ka analysis dekhte hain."
- Page 4 par slider hila kar dikhao ki profit kaise badalta hai.

## Data refresh kaise karein
Model ya data badle to project folder me ye chalao, phir Power BI me **Home > Refresh**:
```
python powerbi/export_for_powerbi.py
```
(Power BI ko `powerbi/data` ki CSV files se jodo, folder ka location mat badalna.)

## Dhyan dene wali baatein
- `.pbix` file sirf Power BI Desktop me banti hai. Ye sirf tumhare laptop par chalegi. Online share karne ke liye Power BI Service (college/work account) chahiye, free personal account se publish nahi hota.
- Scores `customers_scored` me sabhi 4,521 customers ke hain, par model ki accuracy sirf **Test** rows se nikalte hain (Train rows ke scores optimistic hote hain).
