# Why Does This Song Feel Like That?

This is my final project for CMSE 830. It's basically a Streamlit app for exploring songs by how they really feel. You can build playlists by vibe and also test whether "mood" is even a real thing in the data to begin with.

It started as my midterm where I sorted songs into four mood boxes using the two Spotify features which are Valence and Energy. Valence is basically how positive a song sounds and energy is how intense it is. I split both at 0.5 which gave me four moods. For the final I actually went and tested whether those boxes hold up using PCA, k-means and regression and then I let the data make its own mood groups instead of me making them.

## The data

I used the 30,000 Spotify Songs dataset which is from Kaggle. It's about 32833 rows and 23 columns where one row is a song as it shows up in a playlist. The audio features like valence, energy and danceability come from Spotify's API (As informed from the kaggle dataset). The CSV is in this repo under spotify_dataset. I dropped duplicate tracks so each song is only counted once which leaves about 28,000 unique songs.

## What's new since the midterm

Basically the midterm just used my four hand drawn boxes. For the final I actually tested them:

- ran PCA to see how many real dimensions a song's sound has
- ran k-means and compared it to my four boxes with ARI
- did a regression predicting valence with a baseline, a train/validation/test split and 5 fold cross validation
- let the data name its own four moods (Bright, Loud, Mellow and Instrumental) instead of my 0.5 boxes
- added a playlist builder and a similar songs finder

## What the app does

There are five tabs now:

- Find your vibe. Pick a mood filter by genre and drop the max popularity to find the real hidden gems. Also shows a mood map and a playlist of the matches.
- Build a playlist. Pick a vibe or a song you like and get a playlist you can download as a CSV.
- How mood changed over time. Music basically got sadder after about 2013 but stayed just as energetic. There's a year slider to explore it as well.
- Find similar songs. Pick any song and get the closest matches by how they actually sound. It ignores genre on purpose and shows a match percent plus a little note on why it feels that way.
- Is mood even real? This is the one that tests everything. It runs the PCA clustering and regression live and shows the data's own mood groups.

## How to run it

1. clone this repo
2. install the packages
   ```
   pip install -r requirements.txt
   ```
3. run the app from the project folder
   ```
   streamlit run app.py
   ```
4. it opens at http://localhost:8501

The app reads the data from spotify_dataset/spotify_songs.csv so just run it from the project folder so the path works.

## Files

- app.py is the Streamlit app
- analysis.ipynb is the final analysis (PCA, k-means, regression and the data moods)
- eda.ipynb is my earlier exploratory data analysis
- output_images/ has the charts i used in the report and slides
- spotify_dataset/ is the dataset
- requirements.txt is the packages needed
- .streamlit/config.toml is the app theme

## Limitations

- mood is inferred from valence and energy not how people actually feel about a song
- about a quarter of songs sit right on the 0.5 cutoff so their mood label is kind of shaky
- genre comes from the playlist a song was on not an official label
- the same song can show up in multiple playlists so i use unique songs
- the similar songs are just the closest ones by audio features not really a trained recommender
- the data is mostly 2010s so older years are less reliable
- linear regression only catches straight line relationships so R^2 is more of a floor than a ceiling

## AI use

I directed this project and made all the decisions as well. I chose the question, the data approach and the app design and I interpreted the findings myself. I used AI (Claude and ChatGPT) mostly as a coding helper.

Tools and versions. Claude (Anthropic) Claude Opus 4.8 and ChatGPT (OpenAI) GPT-5.1.

Where it was used. Basically just the coding side. The app, the analysis notebook and debugging. It didn't make the analysis calls and it didn't write my report either.

The kinds of prompts i used:
- "how do i write the code to split songs into four moods from valence and energy"
- "can you help me debug this error when i group the dataframe by cluster"
- "how can i turn my four mood boxes into data driven clusters using PCA and k-means"
- "my silhouette score stays around 0.2 at every k does that mean my clusters are bad"
- "how do i add a download button for the playlist in streamlit"

What it helped with. The app code and the five tabs, the PCA, k-means and regression setup, the playlist builder and similar songs finder and the CSS.

How I checked it. I ran the app from a fresh session and clicked through every tab. I ran the notebook top to bottom with fixed seeds so the numbers are stable. I checked the app and notebook actually agree (same R^2 and ARI). I sanity checked stuff against what i expected like the low silhouette and the year barely helping. I also caught that requirements.txt was missing scikit-learn and added it.

What I changed or rejected. The way i first read the release dates was turning year only dates like 2019 into blanks which quietly dropped about 1681 songs. I changed it to just pull the 4 digit year out so those songs stay in. I rejected a check that compared the data moods to my old boxes using a distance built from valence and energy because that was basically unfair. I stuck to methods from class instead of learning and using fancier models.

My own contribution. I chose the question, the dataset and the whole approach, i interpreted every result and i ran and tested everything. I'm responsible for all the code and i can explain what it does, why it fits and how i checked it.