# Member 3 RUNBOOK - FREE-PLAN VERSION (supersedes steps 5-14 of MEMBER3_PLAN.md)

## Read first: what the Free plan means for you (AWS docs, checked today)
- Free plan = US$100 sign-up credit (+ up to US$100 more for activities), **no charges**, but the plan ends after **6 months or when credits run out, whichever is first; then the account closes** and data is kept only 90 days. -> Keep every result also in GitHub/local copies.
- EC2 types marked "Free tier eligible" for accounts created on/after 15 Jul 2025: t3.micro, t3.small, t4g.micro, t4g.small, **c7i-flex.large**, m7i-flex.large (all small; the biggest is 2 vCPU). Check yours: `aws ec2 describe-instance-types --filters Name=free-tier-eligible,Values=true --query "InstanceTypes[*].[InstanceType]" --output text | sort`
- The AWS docs say Free plans exclude services/features that could deplete credits; I could not confirm from the docs whether the console blocks launching a non-eligible type such as c7i.2xlarge. Test it in Phase 4b; if it is blocked, upgrading is the way (the docs: Upgrade plan -> pay-as-you-go beyond credits; remaining credits still apply). Upgrading cannot be undone, so do it as late as possible.
- Consequence: 4 MPI ranks on a 2-vCPU instance are oversubscribed, so the Free plan can prove **deployment and correctness** but not a clean speedup measurement.

## Staged plan
| Stage | Plan | What you do |
|---|---|---|
| 1 | Free | Phases 1-3, 4a (correctness run on c7i-flex.large), 7 (S3 + dashboard on t3.small) |
| 2 | Upgrade to Paid only now | Phase 4b/5: benchmark on c7i.2xlarge (about 1-3 hours, a few US$ of the credits), then stop/terminate |
| Fallback | stay Free | Report 4a correctness run as the AWS evidence, state plainly that scaling was not measured on AWS, and benchmark T=1,2 on your own PC with `nproc` >= 8 (script works there too, WSL2) |

Assumes an AWS account created on or after 15 July 2025 on the **Free plan** (US$100 sign-up credit, up to US$100 more from activities, valid 6 months or until credits run out).
Replace `<BUCKET>` with your bucket name (must be globally unique, lowercase), e.g. `maritime-hpc-<initials>-2026`.
Region used below: `ap-south-1` (Mumbai). Local shell: PowerShell. Repo root: `E:\5th_sem_projects\HPC\Maritime-anomaly-detection`.

## Phase 1 - Account safety and budget (console, ~20 min)
1. Sign in as root once -> Security credentials -> enable MFA on root.
2. IAM -> Users -> Create user `m3-admin` -> attach AdministratorAccess -> enable MFA -> create an access key (CLI use). From now on do not use root.
3. Billing and Cost Management -> Budgets -> Create budget -> Cost budget -> Monthly -> US$30 -> alerts at 50 %, 80 %, 100 % of actual (and 100 % forecasted) to your e-mail. (Creating a Budget is also one of AWS's "earn credits" activities.)
4. Billing -> note the account creation date. Then list what your plan allows (after step 5 below): `aws ec2 describe-instance-types --filters Name=free-tier-eligible,Values=true --query "InstanceTypes[*].[InstanceType]" --output text | sort`  -> expect t3.micro, t3.small, t4g.micro, t4g.small, c7i-flex.large, m7i-flex.large. If it lists only t2.micro/t3.micro your account is a legacy one; tell me.
4b. Do the credit-earning activities: launch an EC2 instance (Phase 4) and create the Budget (step 3). Watch Billing -> Credits for the remaining balance; that page, not the Budget, is your main spend monitor on the Free plan.
5. Local CLI: `winget install Amazon.AWSCLI`, reopen PowerShell, `aws configure` (key, secret, region `ap-south-1`, output `json`), then `aws sts get-caller-identity` -> must show the m3-admin user.
Expect: no charges; 3-4 budget alerts configured.

## Phase 2 - Local manifests, then S3 upload
PowerShell (use `Out-File -Encoding ascii`; plain `>` writes UTF-16 and would break the diff):
```
cd E:\5th_sem_projects\HPC\Maritime-anomaly-detection
$H="E:\5th_sem_projects\HPC\hpc_data"
$B="<BUCKET>"
foreach ($d in "stage4_input","stage4_output","stage5_results") { python src\member3\make_manifest.py "$H\$d" | Out-File -Encoding ascii "manifest_before_$d.txt" }
python src\member3\make_manifest.py ai\outputs | Out-File -Encoding ascii manifest_before_ai_outputs.txt
aws s3 mb s3://$B --region ap-south-1
aws s3api put-public-access-block --bucket $B --public-access-block-configuration BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
aws s3 sync "$H\stage4_input"  s3://$B/stage4_input/
aws s3 sync "$H\stage4_output" s3://$B/stage4_output/
aws s3 sync "$H\stage5_results" s3://$B/stage5_results/
aws s3 sync ai\outputs s3://$B/ai_outputs/
```
Verify the transfer (after-check):
```
foreach ($d in "stage4_input","stage4_output","stage5_results") { aws s3 sync s3://$B/$d "E:\tmp_check\$d"; python src\member3\make_manifest.py "E:\tmp_check\$d" | Out-File -Encoding ascii "manifest_after_$d.txt"; fc "manifest_before_$d.txt" "manifest_after_$d.txt" }
```
Expect: `fc` says "no differences encountered" three times. Total upload ~100-150 MB. (New S3 objects are encrypted at rest by default.) Delete `E:\tmp_check` afterwards.

## Phase 3 - IAM role for EC2 (console)
IAM -> Policies -> Create policy -> JSON:
```
{"Version":"2012-10-17","Statement":[
 {"Effect":"Allow","Action":["s3:ListBucket"],"Resource":"arn:aws:s3:::<BUCKET>"},
 {"Effect":"Allow","Action":["s3:GetObject","s3:PutObject"],"Resource":"arn:aws:s3:::<BUCKET>/*"}]}
```
Name `m3-s3-bucket-access`. IAM -> Roles -> Create role -> AWS service -> EC2 -> attach that policy -> name `m3-ec2-s3-role`.

## Phase 4 - HPC instance on the Free plan (console)
The Free plan only lets you launch the eligible types above. The biggest compute one is `c7i-flex.large` (2 vCPUs, 4 GiB RAM as far as I know - confirm on the launch screen; `m7i-flex.large` has 2 vCPUs and more RAM). So this instance is for **reproducing and validating** Member 1's program on AWS, not for a clean scaling study (4 MPI ranks need `--oversubscribe` on 2 vCPUs).
EC2 -> Launch instance: name `hpc-bench`; AMI Ubuntu Server 24.04 LTS (free-tier-eligible label); type `c7i-flex.large`; new key pair `m3-key` (.pem); Security group: SSH (22) from **My IP** only; storage 30 GiB gp3; Advanced details -> IAM instance profile `m3-ec2-s3-role`.
Connect (PowerShell). If ssh rejects the key permissions: `icacls m3-key.pem /inheritance:r /grant:r "$($env:USERNAME):R"`
```
ssh -i .\m3-key.pem ubuntu@<PUBLIC-IP>
```
On the instance:
```
sudo apt update && sudo apt install -y build-essential openmpi-bin libopenmpi-dev python3-pip git
sudo snap install aws-cli --classic
nproc; free -h; lscpu | grep -E "Model name|Thread|Core|Socket"     # expect nproc = 2
git clone <YOUR-GITHUB-REPO-URL> repo && cd repo                    # src/member3 must be pushed, or use scp
mkdir -p ~/hpc_data
aws s3 sync s3://<BUCKET>/stage4_input  ~/hpc_data/stage4_input
aws s3 sync s3://<BUCKET>/stage4_output ~/hpc_data/stage4_output
mpicc -O3 -fopenmp src/stage4_hybrid_match.c -lm -o src/stage4_hybrid_match
mpirun --version | head -1; gcc --version | head -1                  # record for the README
```
Smoke test (same configuration as Member 1's run; `--oversubscribe` is required here):
```
mkdir -p ~/test_out
OMP_NUM_THREADS=2 OMP_DYNAMIC=FALSE mpirun --oversubscribe --bind-to none -np 4 ./src/stage4_hybrid_match ~/hpc_data/stage4_input ~/test_out
python3 src/member3/compare_stage4.py ~/hpc_data/stage4_output ~/test_out
free -h
```
Expect: 4 lines `Rank k | Region: ... | Results: N | Threads: 2 | Time: x s` with Results 32529 (argentina), 8772 (ecuador_galapagos), 28807 (ghana), 62629 (senegal) = 132,737; then `RESULT: IDENTICAL`. If it is not identical, or the process is killed (out of memory), STOP and send me the output (fallback: `m7i-flex.large`, more RAM).

## Phase 5a - Reproducibility run on AWS (oversubscribed, labelled as such)
```
MPI_EXTRA="--oversubscribe" THREADS="1 2" REPS=5 bash src/member3/run_benchmark.sh ~/hpc_data/stage4_input ~/hpc_data/stage4_output ~/bench_aws
cat ~/bench_aws/logs/compare.txt          # expect 10 lines: RESULT: IDENTICAL
cat ~/bench_aws/benchmark_summary.csv ~/bench_aws/machine.txt
aws s3 cp ~/bench_aws s3://<BUCKET>/benchmarks/aws_c7i_flex_large/ --recursive
```
What this proves: the hybrid program builds and produces the identical 132,737-row result on a cloud VM with 1 and 2 threads per rank. What it does not prove: speedup. Do not quote its speedup/efficiency as scaling evidence (4 and 8 threads share 2 vCPUs).

## Phase 5b - Clean scaling benchmark on your own PC (WSL2)
Only if WSL sees at least 8 logical processors (`nproc` in WSL). If it sees 4-7, only the 1-thread-per-rank setting is clean - tell me your number.
```
wsl
cd /mnt/e/5th_sem_projects/HPC/Maritime-anomaly-detection
nproc; lscpu | grep -E "Model name|Thread|Core|Socket"; free -h
mpicc -O3 -fopenmp src/stage4_hybrid_match.c -lm -o src/stage4_hybrid_match
THREADS="1 2" REPS=5 bash src/member3/run_benchmark.sh /mnt/e/5th_sem_projects/HPC/hpc_data/stage4_input /mnt/e/5th_sem_projects/HPC/hpc_data/stage4_output ~/bench_local
```
Close other heavy programs first; do not run on battery saver. This table (with `machine.txt`) is the speedup/efficiency table for the report; the AWS run is the cloud-reproduction evidence. State both machines in the README.
Alternative for a clean cloud benchmark: upgrade to the Paid plan (remaining credits still apply per AWS FAQ) and use a 8-vCPU `c7i.2xlarge` for about an hour. This is a one-way decision and ends the Free plan's no-overspend protection, so do it only if the course requires cloud-only numbers, and only with the Budget in place.

## Phase 6 - Stop the instance
EC2 console -> instance -> Instance state -> **Stop**. Do not Terminate until the dashboard is finished. Free-plan clock: the plan lasts 6 months from account creation or until credits run out, then the account is suspended and you must upgrade to download data - so keep copies of everything important in GitHub and on your PC, not only in S3.

## Phase 7 - API + dashboard
Run FastAPI + Streamlit on the same `c7i-flex.large` (or a `t3.small`), started only for testing and the demo, stopped afterwards. Open only port 8501 to the audience (My IP for testing). I will write `api.py`, `app.py` and the vessel-location table after you send the metadata column output.

## Phase 8 - Close-out
Fill the TBD cells of README Section 16 with measured numbers, commit `src/member3`, manifests and benchmark logs; screenshot Billing -> Credits and Cost Explorer for the report appendix. Terminate the instance and delete unused volumes/key pairs when finished.

## Phase 6b - Build the dashboard's spatial layer (local, no AWS needed; do this early)
```
cd E:\5th_sem_projects\HPC\Maritime-anomaly-detection
python src\member3\build_vessel_presence.py hpc_data ai\outputs\ai_vessel_anomaly_results.parquet hpc_data\dashboard_data
```
Paste the printed JSON to me. Expect `ais_presence_records` about 2.34 million. Rules for the dashboard (agreed with Member 2): show aggregated 0.1-degree AIS presence, never trajectories or live tracking; vessels with no spatial record show "no spatial record"; `primary_region` is grouping metadata only. Upload `dashboard_data` to `s3://<BUCKET>/dashboard_data/` and include it in the manifests.
