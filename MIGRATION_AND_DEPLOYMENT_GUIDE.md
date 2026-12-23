  # AlignMate CSU — Migration to Your Own GitHub & Supabase

This guide walks you through moving **AlignMate CSU** off the previous owner's GitHub repository and Supabase instance onto **your own GitHub account, your own Supabase project, and your own deployment**, while preventing Supabase free-tier auto-pausing.

---

## Why the Old Setup Keeps Pausing (Key Insights)

1. **Hardcoded old credentials in 3 files:** Right now, the old Supabase project (`ckkiaqgrlwoikjfgyaqy.supabase.co`) is hardcoded in:
   - `src/supabase.ts`
   - `api/keep-alive.js`
   - `scripts/keep-alive.js`
2. **Keep-alive schedule is too tight:** Supabase Free Tier pauses projects after **7 days of inactivity**. Both `.github/workflows/keep-alive.yml` and `vercel.json` currently run `0 2 * * 0` (once every **7 days**). If a single run is delayed or fails, Supabase pauses the database. Changing the schedule to **every 3 days** (`0 2 */3 * *`) eliminates this risk.
3. **`.env` is not ignored by Git yet:** Your current `.gitignore` only ignores `*.local`, not `.env`. You should add `.env` to `.gitignore` before creating local env files so credentials are never committed.
4. **Old SQL files are out of sync with the app:** `supabase-setup.sql` has outdated columns (`username`, `full_name`, `avatar_url`), while `final-cleanup.sql` disables Row Level Security (RLS) completely. Use the clean, unified SQL schema in **Step 2** below instead.

---

## Step 1: Create Your Own Supabase Project

1. Go to [https://supabase.com](https://supabase.com) and sign in with your own account.
2. Click **New Project** and choose a name (e.g. `alignmate-csu`), a strong database password, and a region close to your users (e.g. Singapore / Southeast Asia).
3. Once provisioned, go to **Project Settings → API** and copy:
   - **Project URL** (`https://<your-project-ref>.supabase.co`)
   - **anon / public key** (`eyJ...`)

---

## Step 2: Set Up the Database Schema in Your New Supabase

Open **SQL Editor → New Query** in your Supabase dashboard and run the complete schema below. It matches every table and column used by `Auth.tsx`, `useUserData.ts`, `Camera.tsx`, and `useScanHistory.ts`, with proper Row Level Security (RLS) enabled.

```sql
-- 1. PROFILES TABLE
CREATE TABLE IF NOT EXISTS public.profiles (
  id UUID PRIMARY KEY REFERENCES auth.users(id) ON DELETE CASCADE,
  email TEXT NOT NULL,
  first_name TEXT NOT NULL,
  last_name TEXT NOT NULL,
  id_number TEXT,
  age INTEGER,
  avatar TEXT DEFAULT '/avatars/soldier.png',
  created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
  updated_at TIMESTAMPTZ DEFAULT NOW() NOT NULL
);

-- 2. SCAN HISTORY TABLE
CREATE TABLE IF NOT EXISTS public.scan_history (
  id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
  user_id UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
  posture_type TEXT NOT NULL,
  score INTEGER NOT NULL,
  success BOOLEAN NOT NULL DEFAULT FALSE,
  feedback TEXT,
  scan_date TIMESTAMPTZ DEFAULT NOW() NOT NULL,
  created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL
);

-- 3. WEEKLY PROGRESS TABLE
CREATE TABLE IF NOT EXISTS public.weekly_progress (
  id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
  user_id UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
  week_start_date DATE NOT NULL,
  week_end_date DATE NOT NULL,
  total_scans INTEGER DEFAULT 0,
  successful_scans INTEGER DEFAULT 0,
  average_score DECIMAL(5,2) DEFAULT 0,
  created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
  updated_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
  UNIQUE(user_id, week_start_date)
);

-- 4. INDEXES
CREATE INDEX IF NOT EXISTS idx_scan_history_user_id ON public.scan_history(user_id);
CREATE INDEX IF NOT EXISTS idx_scan_history_created_at ON public.scan_history(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_scan_history_scan_date ON public.scan_history(scan_date DESC);
CREATE INDEX IF NOT EXISTS idx_weekly_progress_user_week ON public.weekly_progress(user_id, week_start_date);

-- 5. ENABLE ROW LEVEL SECURITY (RLS)
ALTER TABLE public.profiles ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.scan_history ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.weekly_progress ENABLE ROW LEVEL SECURITY;

-- Profiles policies (users can only access their own profile)
CREATE POLICY "Users can view own profile"
  ON public.profiles FOR SELECT
  USING (auth.uid() = id);

CREATE POLICY "Users can insert own profile"
  ON public.profiles FOR INSERT
  WITH CHECK (auth.uid() = id);

CREATE POLICY "Users can update own profile"
  ON public.profiles FOR UPDATE
  USING (auth.uid() = id);

-- Scan history policies
CREATE POLICY "Users can view own scans"
  ON public.scan_history FOR SELECT
  USING (auth.uid() = user_id);

CREATE POLICY "Users can insert own scans"
  ON public.scan_history FOR INSERT
  WITH CHECK (auth.uid() = user_id);

-- Weekly progress policies
CREATE POLICY "Users can view own weekly progress"
  ON public.weekly_progress FOR SELECT
  USING (auth.uid() = user_id);

CREATE POLICY "Users can insert own weekly progress"
  ON public.weekly_progress FOR INSERT
  WITH CHECK (auth.uid() = user_id);

CREATE POLICY "Users can update own weekly progress"
  ON public.weekly_progress FOR UPDATE
  USING (auth.uid() = user_id);

-- 6. SAFE KEEP-ALIVE PING FUNCTION (works even with RLS enabled)
CREATE OR REPLACE FUNCTION public.keep_alive_ping()
RETURNS TEXT  
LANGUAGE sql
SECURITY DEFINER
AS $$
  SELECT 'ok'::TEXT;
$$;

GRANT EXECUTE ON FUNCTION public.keep_alive_ping() TO anon, authenticated;
```

### Important Auth Setting to Check
In Supabase Dashboard → **Authentication → Providers → Email**:
- In `src/pages/Auth.tsx`, after `supabase.auth.signUp()`, the app immediately inserts a row into `profiles` and redirects to `/home`.
- If **"Confirm email"** is turned **ON**, the user does not have an active session immediately after signup, which will cause the `profiles` insert to fail under RLS.
- **For the smoothest setup with the current code:** turn **Confirm email OFF** (or later move profile creation into an `on_auth_user_created` database trigger).

---

## Step 3: Replace Hardcoded Credentials with Environment Variables

### 3.1 Update `.gitignore`
Add `.env` to `.gitignore` so your keys are never pushed to GitHub:
```gitignore
.env
.env.*
!.env.example
```

### 3.2 Create `.env` (local) and `.env.example` (committed)
Create `.env` in the project root:
```env
VITE_SUPABASE_URL=https://YOUR_PROJECT_REF.supabase.co
VITE_SUPABASE_ANON_KEY=YOUR_SUPABASE_ANON_KEY
```

### 3.3 Update the 3 Files That Reference Supabase
1. **`src/supabase.ts`**:
   ```ts
   import { createClient } from '@supabase/supabase-js';

   const supabaseUrl = import.meta.env.VITE_SUPABASE_URL;
   const supabaseKey = import.meta.env.VITE_SUPABASE_ANON_KEY;

   if (!supabaseUrl || !supabaseKey) {
     throw new Error('Missing VITE_SUPABASE_URL or VITE_SUPABASE_ANON_KEY');
   }

   const supabase = createClient(supabaseUrl, supabaseKey);

   export default supabase;
   ```
2. **`api/keep-alive.js`**: Remove the hardcoded fallback URL and anon key so it strictly reads `process.env.VITE_SUPABASE_URL` and `process.env.VITE_SUPABASE_ANON_KEY` (and optionally call `supabase.rpc('keep_alive_ping')`).
3. **`scripts/keep-alive.js`**: Remove the hardcoded fallback URL and anon key so it strictly reads `process.env.SUPABASE_URL` / `process.env.VITE_SUPABASE_URL` and `process.env.SUPABASE_ANON_KEY` / `process.env.VITE_SUPABASE_ANON_KEY`.

---

## Step 4: Move the Project to Your Own GitHub Repository

Right now, your local git `origin` points to:
`https://github.com/Dextarfinity/alignmate--commission.git`

To move it to your own GitHub account:

1. Create a **new empty repository** on your GitHub account (e.g. `alignmate-csu`) — do **not** initialize it with a README or `.gitignore`.
2. In your project terminal, repoint `origin` and push:
   ```powershell
   git remote set-url origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO_NAME>.git
   git remote -v
   git add .
   git commit -m "Migrate Supabase config to environment variables"
   git push -u origin main
   ```
   *(If your local branch is named `master` instead of `main`, push `master` or rename it with `git branch -M main` first.)*

---

## Step 5: Prevent Supabase Pausing (GitHub Actions Keep-Alive)

1. In your new GitHub repository, go to **Settings → Secrets and variables → Actions → New repository secret** and add:
   - `SUPABASE_URL` → `https://<your-project-ref>.supabase.co`
   - `SUPABASE_ANON_KEY` → `<your-anon-key>`
2. Update `.github/workflows/keep-alive.yml` schedule from every 7 days (`0 2 * * 0`) to **every 3 days**:
   ```yaml
   on:
     schedule:
       - cron: '0 2 */3 * *'
     workflow_dispatch:
   ```
3. Go to the **Actions** tab in your GitHub repo, select **Supabase Keep-Alive**, and click **Run workflow** to verify it passes immediately.

> **Tip:** Once GitHub Actions keep-alive is working, you can remove the duplicate `crons` block from `vercel.json` (Vercel Hobby plan also restricts cron frequency/reliability compared to GitHub Actions).

---

## Step 6: Deploy Your Own Live App (Vercel + Optional Android APK)

### Web Deployment (Vercel)
1. Go to [https://vercel.com](https://vercel.com), sign in with your GitHub account, and click **Add New → Project**.
2. Import your new `<YOUR_USERNAME>/<YOUR_REPO_NAME>` repository.
3. Under **Environment Variables**, add:
   - `VITE_SUPABASE_URL`
   - `VITE_SUPABASE_ANON_KEY`
4. Click **Deploy**.
5. After deployment, copy your Vercel URL (e.g. `https://alignmate-csu.vercel.app`) and add it to Supabase under **Authentication → URL Configuration → Site URL** and **Redirect URLs**.

### Android APK (If You Also Distribute Mobile)
Because Vite bakes `VITE_*` variables into the bundle at build time, rebuild and sync Capacitor after updating `.env`:
```powershell
npm run build
npx cap sync android
```
Then build a fresh APK in Android Studio (`npm run open:android`).

---

## Quick Verification Checklist

- [ ] New Supabase project created and schema SQL executed cleanly.
- [ ] `profiles`, `scan_history`, and `weekly_progress` tables visible in Supabase Table Editor with RLS enabled.
- [ ] Hardcoded old URL (`ckkiaqgrlwoikjfgyaqy.supabase.co`) removed from `src/supabase.ts`, `api/keep-alive.js`, and `scripts/keep-alive.js`.
- [ ] `.env` added to `.gitignore` and populated locally.
- [ ] `git remote` updated to your GitHub repo and pushed.
- [ ] GitHub Actions secrets (`SUPABASE_URL`, `SUPABASE_ANON_KEY`) added, schedule set to `0 2 */3 * *`, and manual run succeeds.
- [ ] Vercel deployed with `VITE_SUPABASE_URL` and `VITE_SUPABASE_ANON_KEY`, and signup/login/scan-saving tested end-to-end.
