#!/usr/bin/env bash
# Build, push, and deploy DocIntel to AWS Lambda as a container image with
# real HTTP response streaming via a Function URL.
#
# NOT verified end-to-end against a real AWS account — this environment has
# no AWS credentials configured, so these commands are written carefully
# against documented AWS CLI/Lambda behavior but haven't actually been run.
# Flagging that explicitly rather than presenting an unexecuted script as
# something already proven to work.
#
# Why a Function URL and not API Gateway: API Gateway (REST or HTTP API)
# buffers the entire Lambda response before returning anything to the client
# — it has no equivalent of RESPONSE_STREAM invoke mode. A Lambda Function
# URL does support RESPONSE_STREAM natively, which is what actually lets
# /query/stream's chunks reach the client incrementally instead of arriving
# as one lump after the whole answer has finished generating.
set -euo pipefail

AWS_REGION="${AWS_REGION:-us-east-1}"
AWS_ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"
ECR_REPO="docintel"
IMAGE_TAG="latest"
FUNCTION_NAME="docintel-api"
ROLE_NAME="docintel-lambda-role"
IMAGE_URI="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/${ECR_REPO}:${IMAGE_TAG}"

# --- 1. Build the image locally --------------------------------------------
# --platform linux/amd64 matters if you're building on Apple Silicon: Lambda
# runs x86_64 (or arm64, but ONLY if you explicitly configure the function
# for arm64 too) — a locally-built arm64 image on an M-series Mac will fail
# to run on a default x86_64 Lambda function with an opaque exec-format error,
# not a helpful one.
docker build --platform linux/amd64 -t "${ECR_REPO}:${IMAGE_TAG}" .

# --- 2. Ensure the ECR repository exists, then authenticate docker to it ---
aws ecr describe-repositories --repository-names "${ECR_REPO}" --region "${AWS_REGION}" \
  || aws ecr create-repository --repository-name "${ECR_REPO}" --region "${AWS_REGION}"

aws ecr get-login-password --region "${AWS_REGION}" \
  | docker login --username AWS --password-stdin "${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"

# --- 3. Tag and push --------------------------------------------------------
docker tag "${ECR_REPO}:${IMAGE_TAG}" "${IMAGE_URI}"
docker push "${IMAGE_URI}"

# --- 4. IAM execution role (only if it doesn't already exist) --------------
# Minimal trust policy + the AWS-managed basic-execution policy (CloudWatch
# Logs write access — nothing more). A real deployment touching other AWS
# services (S3 for document uploads, a managed vector DB, etc.) would need
# additional policies attached here; this is deliberately the minimum that
# makes the function invocable and its logs visible.
aws iam get-role --role-name "${ROLE_NAME}" >/dev/null 2>&1 || {
  aws iam create-role \
    --role-name "${ROLE_NAME}" \
    --assume-role-policy-document '{
      "Version": "2012-10-17",
      "Statement": [{
        "Effect": "Allow",
        "Principal": {"Service": "lambda.amazonaws.com"},
        "Action": "sts:AssumeRole"
      }]
    }'
  aws iam attach-role-policy \
    --role-name "${ROLE_NAME}" \
    --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole
  echo "Waiting for IAM role propagation..."
  sleep 10
}
ROLE_ARN="arn:aws:iam::${AWS_ACCOUNT_ID}:role/${ROLE_NAME}"

# --- 5. Create (or update) the Lambda function ------------------------------
# Memory is set well above Lambda's 128MB default on purpose: the embedding
# model + cross-encoder + torch loaded in memory (Part D/F's "load once at
# import" pipeline) need real headroom, and Lambda scales allocated CPU
# proportionally with memory — under-provisioning memory here doesn't just
# risk an out-of-memory kill, it also makes model inference slower.
# Timeout is set above Lambda's 3s default because model loading on a cold
# start, plus a real hybrid-retrieve + rerank + generate round trip, routinely
# exceeds a few seconds.
if aws lambda get-function --function-name "${FUNCTION_NAME}" --region "${AWS_REGION}" >/dev/null 2>&1; then
  aws lambda update-function-code \
    --function-name "${FUNCTION_NAME}" \
    --image-uri "${IMAGE_URI}" \
    --region "${AWS_REGION}"
else
  aws lambda create-function \
    --function-name "${FUNCTION_NAME}" \
    --package-type Image \
    --code ImageUri="${IMAGE_URI}" \
    --role "${ROLE_ARN}" \
    --memory-size 3008 \
    --timeout 60 \
    --region "${AWS_REGION}"
fi

# --- 6. Function URL with RESPONSE_STREAM -----------------------------------
# auth-type NONE = publicly invocable with no IAM auth, the simplest setup
# for a demo/personal project. A real deployment serving real user data
# would use auth-type AWS_IAM (or an authorizer in front of it) instead —
# noting that trade-off rather than silently picking the insecure default.
aws lambda create-function-url-config \
  --function-name "${FUNCTION_NAME}" \
  --auth-type NONE \
  --invoke-mode RESPONSE_STREAM \
  --region "${AWS_REGION}" \
  || aws lambda update-function-url-config \
  --function-name "${FUNCTION_NAME}" \
  --invoke-mode RESPONSE_STREAM \
  --region "${AWS_REGION}"

# Public Function URLs still need an explicit resource policy permitting
# unauthenticated invocation — create-function-url-config alone doesn't grant
# it. Skipping this step is a common reason a fresh Function URL 403s.
aws lambda add-permission \
  --function-name "${FUNCTION_NAME}" \
  --statement-id FunctionURLAllowPublicAccess \
  --action lambda:InvokeFunctionUrl \
  --principal "*" \
  --function-url-auth-type NONE \
  --region "${AWS_REGION}" \
  2>/dev/null || true   # already granted on a re-run

FUNCTION_URL="$(aws lambda get-function-url-config \
  --function-name "${FUNCTION_NAME}" \
  --region "${AWS_REGION}" \
  --query FunctionUrl --output text)"

echo "Function URL: ${FUNCTION_URL}"

# --- 7. Prove streaming actually streams ------------------------------------
# -N disables curl's own output buffering — without it, curl can visually
# LOOK like it received one lump response even when the server genuinely
# streamed it, because curl would buffer internally before printing anything.
# With -N, running this and watching tokens appear with visible pauses
# between them (not all at once after one long pause) is the actual proof:
# a plain non-streaming endpoint pauses once, then prints everything at once;
# a real stream pauses between EVERY token as it's generated.
curl -N -X POST "${FUNCTION_URL}query/stream" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the refund policy?"}'
