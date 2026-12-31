# Pass marks

These rules decide whether a price gap is real enough to paper trade. They were written before any futures prices were tested.

A gap must pass all four marks. One fail is a fail.

| Mark | Rule |
|---|---|
| 1. Real | The chance of snap-back is above 97.5% |
| 2. Lasting | It makes a profit after costs in both the earlier and the later period |
| 3. Tough | It still makes a profit with costs doubled and trades one extra day late |
| 4. Alive | The chance of snap-back in the later period alone is above 80% |

Trend following and stocks must pass marks 2 and 3. Their profit is counted after subtracting interest on cash.

## How each mark is measured

| Item | Setting |
|---|---|
| Gap | log(price A / price B) |
| Stretch | Distance from the 250-day average, divided by its 250-day standard deviation |
| Snap-back test | Bayesian regression of the next 5-day move on stretch, starting one day late |
| Noise | Student-t, with moves divided by recent volatility |
| Starting belief | Normal, mean = 0, standard deviation = 0.04 |
| Sampling | Every fifth day, averaged over all five possible starting days |
| Position | Minus half the stretch, limited to between -1 and 1 |
| Trading | Checked daily, changed only if it is more than 0.5 from target |
| Delay | One day after the signal |
| Cost | 0.3% for a round trip |
| Periods | Split at 1 January 2008 if there are at least 5 years before it, otherwise split in half |
| Minimum history | 2,500 trading days |

## Futures data

- Both sides use the same delivery month.
- Both sides switch to the next month on the same day, 10 trading days before the first one expires.
- Moves are measured within one pair of contracts, never across a switch.

## Testing more than one gap

Mark 1 gets harder with every gap tested:

    required chance = 1 - 0.025 / number of gaps tested

Every gap counts, including the ones that fail. Changing a setting and testing again counts as another gap.

## After the result

- A pass allows paper trading. It does not allow real money.
- A fail stays in the results folder. The rules are not changed to rescue it.
- A fail means not proven. It does not mean the gap is fake.

## What was already known

Nine gaps were tested on spot prices before this file was written. Only Brent against WTI passed. The futures test covers many of the same years, so a pass shows the gap can be traded. It is not fresh proof that the gap exists. Fresh proof can only come from prices after this file was committed.

## How strict these marks are

Each row was simulated with 4,500 days of prices that have fat tails and changing volatility.

| Simulated gap | Passed all four |
|---|---|
| Random walk | 1% of 200 |
| Worked for the first half, then stopped | 10% of 80 |
| Real, as strong as oil after 2008 | 62% of 60 |
| Real, as strong as oil since 1987 | 83% of 40 |

## Changes

Any change is listed here with its date and reason. Results from before the change keep the old marks.

| Date | Change | Reason |
|---|---|---|
| 30 December 2026 | A gap that stood still for more than 20% of weeks is rejected | The snap-back test cannot measure it. No futures prices had been tested when this was added |


| 30 December 2026 | Each switch to the next contract costs a full round trip on the position held, and the last position is closed at the end | Both are real costs. No futures prices had been tested when this was added |


| Date | Change | Reason |
|---|---|---|
| 30 December 2026 | A gap that stood still for more than 20% of weeks is rejected | The snap-back test cannot measure it. No futures prices had been tested when this was added |
| 30 December 2026 | Each switch to the next contract costs a full round trip on the position held, and the last position is closed at the end | Both are real costs. No futures prices had been tested when this was added |
